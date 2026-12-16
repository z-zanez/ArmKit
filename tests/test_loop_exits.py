"""Source loop exits preserve lazy control, state and the nearest-loop scope."""

import inspect
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import FrontendError, Kernel, Schedule, input_tensor, jit, kernel, load_function, region, static_range
from aks.control_flow import regions
from aks.editor import SourceIndex
from test_auto_schedule import offline_compiler, TARGET


@kernel
def bounded(x, count, stop):
    value = x
    total = 0
    for i in range(count):
        if i >= stop:
            break
        if i % 2 == 0:
            continue
        value = value * .5 + .125
        total += 1
    return value, total


@kernel
def conditional_local(x, count):
    value = x
    for i in range(count):
        if i % 2 == 0:
            temporary = value + 1
        else:
            continue
        value = temporary * .5
    return value


@kernel
def nested(x, count):
    value = x
    total = 0
    for i in range(count):
        if i == 1:
            continue
        for j in range(5):
            if j == 2:
                break
            total += 1
            value = value + .25
        if i >= 3:
            break
        value = value * .5
    return value, total


@kernel
def descending(x):
    value = x
    for i in range(9, -3, -2):
        if i == 7:
            continue
        if i <= 1:
            break
        value += i.cast('f32')
    return value


@kernel
def while_exits(x, count, stop):
    value = x
    i = 0
    while i < count:
        i += 1
        if i >= stop:
            break
        if i % 2 == 0:
            continue
        value = value * .5
    return value, i


@kernel
def tuple_exits(x, count):
    pair = (x, [x + 1])
    for i in range(count):
        left, right = pair
        if i == 3:
            break
        if i == 1:
            continue
        pair = (right[0], [left + right[0]])
    return pair


@kernel
def named_exit(x, count):
    value = x
    with region('outer'):
        for i in range(count):
            with region('stop'):
                if i >= 2:
                    break
            value += 1
    return value


@kernel
def changing_count(x, count):
    value = x
    for i in range(count):
        count -= 1
        value += 1
        if i == 3:
            break
    return value, count


@kernel
def static_exits(x):
    value = x
    for i in static_range(7):
        if i == 5:
            break
        if i % 2 == 0:
            continue
        value += float(i)
    return value, i


@kernel
def typed_exits(x, count):
    value = x
    for i in range(count):
        if i == 1:
            continue
        value += 1
        if i == 3:
            break
    return value


def walk(graph):
    for node in graph.nodes:
        yield node
        for _, child in regions(node): yield from walk(child)


def scalar(value): return np.array(value, 'i4')


def cases():
    x = np.arange(21, dtype='f4').reshape(3, 7) / 16
    for count, stop in ((-2, 9), (0, 9), (1, 0), (6, 5), (9, 3), (2147483647, 1)):
        active = range(max(0, min(count, stop)))
        expected = x.copy()
        total = 0
        for i in active:
            if i % 2:
                expected = expected * .5 + .125
                total += 1
        yield bounded, (x, scalar(count), scalar(stop)), (expected, scalar(total))
    for count in (0, 3, 8):
        expected = x.copy()
        for _ in range((count+1)//2): expected = (expected+1)*.5
        yield conditional_local, (x, scalar(count)), (expected,)
        expected, total = x.copy(), 0
        for i in range(count):
            if i == 1: continue
            expected += .5
            total += 2
            if i >= 3: break
            expected *= .5
        yield nested, (x, scalar(count)), (expected, scalar(total))
    yield descending, (x,), (x+17,)
    for count, stop in ((-1, 2), (8, 5), (8, 20), (2147483647, 1)):
        expected, steps = x.copy(), 0
        for i in range(1, max(0, min(count, stop))+1):
            steps = i
            if i >= stop: break
            if i % 2: expected *= .5
        yield while_exits, (x, scalar(count), scalar(stop)), (expected, scalar(steps))
    yield tuple_exits, (x, scalar(9)), (x*2+1, x*3+2)
    yield named_exit, (x, scalar(2147483647)), (x+2,)
    yield changing_count, (x, scalar(6)), (x+4, scalar(2))
    yield static_exits, (x,), (x+4, scalar(5))


def trace(function, arrays):
    names = tuple(function.signature.parameters)
    dtypes = dict(int8='i8', uint8='u8', int32='i32', float16='f16', bfloat16='bf16', float32='f32', float64='f64')
    inputs = tuple(input_tensor(name, a.shape, dtypes[a.dtype.name])
                   for name, a in zip(names, arrays))
    return function.trace(*inputs), dict(zip(names, arrays))


def flatten(value):
    if isinstance(value, (tuple, list)):
        return tuple(a for part in value for a in flatten(part))
    return (value,)


class LoopExitTests(unittest.TestCase):
    def test_storage_types_and_short_trips(self):
        for dtype in ('i1', 'u1', 'i4', 'f2', 'f4', 'f8'):
            x = np.arange(35).astype(dtype).reshape(5, 7)
            for count in (0, 1, 2, 4, 6):
                graph, bindings = trace(typed_exits, (x, scalar(count)))
                expected = x.copy()
                for i in range(min(count, 4)):
                    if i != 1: np.add(expected, np.array(1, dtype), out=expected)
                np.testing.assert_array_equal(graph.interpret(**bindings)[0], expected)

    def test_reference_and_serialization_against_independent_results(self):
        for function, arrays, expected in cases():
            graph, bindings = trace(function, arrays)
            for current in (graph, Kernel.from_json(graph.to_json())):
                for result, reference in zip(current.interpret(**bindings), expected):
                    np.testing.assert_array_equal(result, reference)

    def test_both_emitters_and_lazy_break_condition(self):
        compiler = offline_compiler()
        seen = set()
        for function, arrays, _ in cases():
            if function.__name__ in seen: continue
            seen.add(function.__name__)
            graph, _ = trace(function, arrays)
            for backend in ('llvm', 'c'):
                for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                    source, _, _ = compiler._source(graph, backend, schedule, TARGET)
                    self.assertTrue(source)
                    if backend == 'llvm':
                        from llvmlite import binding
                        binding.parse_assembly(source).verify()
        graph, _ = trace(while_exits, (np.ones((3, 7), 'f4'), scalar(4), scalar(3)))
        loop = next(n for n in graph.nodes if n.op == 'while_result')
        condition = dict(regions(loop))['condition']
        self.assertTrue(any(n.op == 'conditional_result' for n in condition.nodes))
        graph, _ = trace(named_exit, (np.ones((3, 7), 'f4'), scalar(4)))
        self.assertEqual({dict(n.attrs).get('region_name') for n in walk(graph)}- {None}, {'outer', 'stop'})

    def test_invalid_state_and_scopes_have_source_diagnostics(self):
        @kernel
        def bad_type(x, count):
            value = x
            for i in range(count):
                if i > 1:
                    value = value.cast('f64')
                    break
            return value
        @kernel
        def early_return(x, count):
            for i in range(count):
                if i > 1: return x.cast('f64')
            return x
        @kernel
        def static_exit(x, count):
            value = x
            for i in static_range(3):
                if i == count: break
                value += 1
            return value
        for function, args, message in (
            (bad_type, (input_tensor('x', (3,)), input_tensor('count', (), 'i32')), 'shape|dtype'),
            (early_return, (input_tensor('x', (3,)), input_tensor('count', (), 'i32')), 'return'),
            (static_exit, (input_tensor('x', (3,)), input_tensor('count', (), 'i32')), 'static_range')):
            with self.assertRaisesRegex(FrontendError, message) as error: function.trace(*args)
            self.assertTrue(error.exception.filename.endswith('test_loop_exits.py'))

    def test_editor_accepts_runtime_exits(self):
        for function in (bounded, conditional_local, nested, while_exits, named_exit, static_exits):
            source = 'from aks import kernel, region\n'+inspect.getsource(function.function)
            self.assertFalse(SourceIndex(source).findings)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm execution')
class NativeLoopExitTests(unittest.TestCase):
    def test_storage_types_both_backends(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        for backend in ('llvm', 'c'):
            for dtype in ('i1', 'u1', 'i4', 'f2', 'f4', 'f8'):
                x = np.arange(35).astype(dtype).reshape(5, 7)
                schedules = [Schedule()]
                if dtype != 'f8': schedules.append(Schedule(matrix_engine='sve', tile=(1, 32, 1)))
                for schedule in schedules:
                    with jit(typed_exits, compiler=compiler, backend=backend, schedule=schedule) as program:
                        count = scalar(0)
                        with program.prepare(x, count) as call:
                            for n in (0, 1, 2, 4, 6):
                                count[...] = n
                                expected = x.copy()
                                for i in range(min(n, 4)):
                                    if i != 1: np.add(expected, np.array(1, dtype), out=expected)
                                np.testing.assert_array_equal(call(), expected)
            print('NATIVE_TYPED_LOOP_EXITS_PASS', backend, flush=True)

    def test_source_replay_and_compiler_free_export_both_backends(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        for backend in ('llvm', 'c'):
            for function, arrays, expected in cases():
                for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                    with jit(function, compiler=compiler, backend=backend, schedule=schedule) as program:
                        with program.prepare(*arrays) as call:
                            for _ in range(2):
                                for result, reference in zip(flatten(call()), expected):
                                    np.testing.assert_array_equal(result, reference)
                            if function is bounded and int(arrays[1]) == 6:
                                with tempfile.TemporaryDirectory() as temporary:
                                    destination = Path(temporary)/'loop'
                                    call.export(destination)
                                    from unittest.mock import patch
                                    with patch.object(Compiler, '__init__', side_effect=AssertionError('compiler on load')):
                                        with load_function(destination) as deployed:
                                            for result, reference in zip(flatten(deployed(*arrays)), expected):
                                                np.testing.assert_array_equal(result, reference)
            print('NATIVE_SOURCE_LOOP_EXITS_PASS', backend, flush=True)


if __name__ == '__main__': unittest.main()
