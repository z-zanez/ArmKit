"""Runtime range and chained-comparison semantics against ordinary Python."""

import os
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import FrontendError, Kernel, KernelAssertionError, Schedule, input_tensor, jit, kernel, load_function
from test_auto_schedule import TARGET, offline_compiler


@kernel
def accumulate(start, stop, step):
    total = 0
    count = 0
    last = 0
    for i in range(start, stop, step):
        total += i
        count += 1
        last = i
    return total, count, last


@kernel
def unit_range(start, stop):
    total = 0
    for i in range(start, stop):
        total += i
    return total


@kernel
def exits(start, stop, step):
    total = 0
    count = 0
    for i in range(start, stop, step):
        count += 1
        if count > 4:
            break
        if i % 2 == 0:
            continue
        total += i
    return total, count


@kernel
def nested(start, stop, step):
    total = 0
    for i in range(start, stop, step):
        for j in range(0, i, 2):
            total += j
    return total


@kernel
def check_only(x, start, stop, step):
    for i in range(start, stop, step):
        assert i < 4, 'iteration bound'
    return x


@kernel
def pure_loop(start, stop):
    for i in range(start, stop):
        pass
    return start


@kernel
def branch_range(x, start, stop, step):
    if start < stop:
        for i in range(start, stop, step):
            x += i.cast('f32')
    return x


@kernel
def helper(x):
    assert x > 0, 'helper input must be positive'
    return x + 1


@kernel
def chained(x, low, high):
    return low < x <= high, low != x != high, high >= x > low


@kernel
def lazy_comparison(x, high):
    return 0 < x < helper(x) <= high


@kernel
def once_comparison(x, high):
    return 0 < helper(x) <= high


@kernel
def chain_in_loop(x, high):
    count = 0
    while 0 < x < high:
        count += 1
        x += 1
    return count


def wrapped(value):
    return (int(value) + 2**31) % 2**32 - 2**31


def reference(start, stop, step):
    values = list(range(start, stop, step))
    return wrapped(sum(values)), len(values), values[-1] if values else 0


CASES = ((0, 7, 2), (7, 0, -2), (0, 0, 1), (3, 0, 2), (0, 3, -2),
         (-5, 6, 3), (2147483646, 2147483647, 2), (-2147483647, -2147483648, -2),
         (-2147483648, 2147483647, 2147483647), (2147483647, -2147483648, -2147483648),
         (-1, -2147483648, -2147483648), (0, 2147483647, 2147483647))


def range_graph(function=accumulate):
    return function.trace(*(input_tensor(n, (), 'i32') for n in ('start', 'stop', 'step')))


class SourceRangeTests(unittest.TestCase):
    def test_ranges_against_python(self):
        graph = range_graph()
        for candidate in (graph, Kernel.from_json(graph.to_json())):
            for case in CASES:
                actual = candidate.interpret(**dict(zip(('start', 'stop', 'step'), (np.array(v, 'i4') for v in case))))
                self.assertEqual(tuple(int(v) for v in actual), reference(*case), case)

    def test_two_bound_nested_and_pure_loops(self):
        start, stop = input_tensor('start', (), 'i32'), input_tensor('stop', (), 'i32')
        for a, b in ((-3, 8), (8, 3), (0, 0)):
            value = unit_range.trace(start, stop).interpret(start=np.array(a, 'i4'), stop=np.array(b, 'i4'))[0]
            self.assertEqual(int(value), sum(range(a, b)))
            value = pure_loop.trace(start, stop).interpret(start=np.array(a, 'i4'))[0]
            self.assertEqual(int(value), a)
        value = range_graph(nested).interpret(start=np.array(0, 'i4'), stop=np.array(7, 'i4'), step=np.array(2, 'i4'))[0]
        self.assertEqual(int(value), sum(j for i in range(0, 7, 2) for j in range(0, i, 2)))

    def test_exits_and_oversized_trip_domain(self):
        graph = range_graph(exits)
        for case in ((-2147483648, 2147483647, 1), (2147483647, -2147483648, -1), (0, 8, 1)):
            total, count = 0, 0
            for i in range(*case):
                count += 1
                if count > 4: break
                if i % 2 == 0: continue
                total += i
            actual = graph.interpret(**dict(zip(('start', 'stop', 'step'), (np.array(v, 'i4') for v in case))))
            self.assertEqual(tuple(int(v) for v in actual), (wrapped(total), count))
        self.assertEqual(tuple(int(v) for v in exits.trace(-2147483648, 2147483647, 1).interpret()), (4, 5))

    def test_editor_and_composed_example(self):
        from aks.editor import SourceIndex
        from examples.source_strided_accumulate import strided_accumulate
        for function in (accumulate.function, lazy_comparison.function, once_comparison.function):
            source = 'from aks import kernel\n' + inspect.getsource(function)
            self.assertFalse(SourceIndex(source).findings)
        graph = kernel(strided_accumulate).trace(input_tensor('x', (35,)),
            *(input_tensor(n, (), 'i32') for n in ('start', 'stop', 'step')))
        actual = graph.interpret(x=np.arange(35, dtype='f4'), start=np.array(-2, 'i4'),
                                 stop=np.array(39, 'i4'), step=np.array(3, 'i4'))
        wanted = [i for i in range(-2, 39, 3) if 0 <= i < 35]
        self.assertEqual(tuple(float(v) for v in actual), (sum(wanted), len(wanted)))
        for backend in ('llvm', 'c'):
            offline_compiler()._source(graph, backend, Schedule(matrix_engine='sve', tile=(1, 32, 1)), TARGET)

    def test_zero_step_is_not_hidden_by_empty_output_or_zero_trip(self):
        graph = check_only.trace(input_tensor('x', (0,)), *(input_tensor(n, (), 'i32') for n in ('start', 'stop', 'step')))
        with self.assertRaisesRegex(KernelAssertionError, 'step must not be zero'):
            graph.interpret(x=np.zeros(0, 'f4'), start=np.array(0, 'i4'), stop=np.array(0, 'i4'), step=np.array(0, 'i4'))
        graph = branch_range.trace(input_tensor('x', (3,)), *(input_tensor(n, (), 'i32') for n in ('start', 'stop', 'step')))
        graph.interpret(x=np.zeros(3, 'f4'), start=np.array(3, 'i4'), stop=np.array(0, 'i4'), step=np.array(0, 'i4'))
        with self.assertRaisesRegex(KernelAssertionError, 'step must not be zero'):
            graph.interpret(x=np.zeros(3, 'f4'), start=np.array(0, 'i4'), stop=np.array(3, 'i4'), step=np.array(0, 'i4'))

    def test_chains_and_short_circuit(self):
        graph = chained.trace(*(input_tensor(n, (), 'i32') for n in ('x', 'low', 'high')))
        for x, low, high in ((0, -1, 1), (0, 0, 1), (1, 0, 1), (-5, 0, -1)):
            values = graph.interpret(**{n: np.array(v, 'i4') for n, v in zip(('x', 'low', 'high'), (x, low, high))})
            self.assertEqual(tuple(bool(v) for v in values), (low < x <= high, low != x != high, high >= x > low))
        graph = lazy_comparison.trace(input_tensor('x', (), 'i32'), input_tensor('high', (), 'i32'))
        for x in (-1, 0, 1, 8):
            value = graph.interpret(x=np.array(x, 'i4'), high=np.array(7, 'i4'))[0]
            self.assertEqual(bool(value), 0 < x < x + 1 <= 7)
        once = once_comparison.trace(input_tensor('x', (), 'i32'), input_tensor('high', (), 'i32'))
        self.assertEqual(sum(n.op == 'assertion' for n in once.nodes), 1)
        graph = chain_in_loop.trace(input_tensor('x', (), 'i32'), input_tensor('high', (), 'i32'))
        self.assertEqual(int(graph.interpret(x=np.array(2, 'i4'), high=np.array(7, 'i4'))[0]), 5)

    def test_source_errors_and_static_arguments(self):
        x = input_tensor('x', (), 'i32')
        for bad in (input_tensor('bad', (2,), 'i32'), input_tensor('bad', (), 'f32'), True):
            with self.assertRaises(FrontendError): accumulate.trace(x, x, bad)
        with self.assertRaisesRegex(FrontendError, 'step'): accumulate.trace(x, x, 0)
        with self.assertRaisesRegex(FrontendError, 'scalar Boolean'):
            chained.trace(input_tensor('x', (3,), 'i32'), x, x)
        value = accumulate.trace(-3, 9, 2).interpret()
        self.assertEqual(tuple(int(v) for v in value), reference(-3, 9, 2))

    def test_both_codegen_paths(self):
        from llvmlite import binding
        compiler = offline_compiler()
        graphs = [range_graph(), range_graph(exits), range_graph(nested),
                  lazy_comparison.trace(input_tensor('x', (), 'i32'), input_tensor('high', (), 'i32'))]
        for graph in graphs:
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                for backend in ('llvm', 'c'):
                    source, _, _ = compiler._source(graph, backend, schedule, TARGET)
                    if backend == 'llvm': binding.parse_assembly(source).verify()


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled native target required')
class NativeSourceRangeTests(unittest.TestCase):
    def test_range_boundaries_replay_and_deployment(self):
        from aks.runtime import Compiler
        for backend in ('llvm', 'c'):
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                arrays = tuple(np.array(v, 'i4') for v in CASES[0])
                with jit(accumulate, backend=backend, schedule=schedule) as function:
                    with function.prepare(*arrays) as call:
                        for case in CASES:
                            for array, value in zip(arrays, case): array[...] = value
                            self.assertEqual(tuple(int(v) for v in call()), reference(*case))
                        arrays[-1][...] = 0
                        with self.assertRaisesRegex(RuntimeError, 'status'): call()
                        for array, value in zip(arrays, CASES[0]): array[...] = value
                        with tempfile.TemporaryDirectory() as directory:
                            destination = Path(directory) / 'range'
                            call.export(destination)
                            with patch.object(Compiler, '__init__', side_effect=AssertionError('compiler on load')):
                                with load_function(destination) as loaded:
                                    self.assertEqual(tuple(int(v) for v in loaded(*arrays)), reference(*CASES[0]))
                print('NATIVE_RANGE_BOUNDARIES_PASS', backend, schedule.matrix_engine, flush=True)

    def test_exits_nested_loops_and_lazy_chains(self):
        for backend in ('llvm', 'c'):
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                with jit(exits, backend=backend, schedule=schedule) as function:
                    values = function(np.array(-2147483648, 'i4'), np.array(2147483647, 'i4'), np.array(1, 'i4'))
                    self.assertEqual(tuple(int(v) for v in values), (4, 5))
                with jit(nested, backend=backend, schedule=schedule) as function:
                    value = function(np.array(0, 'i4'), np.array(7, 'i4'), np.array(2, 'i4'))
                    self.assertEqual(int(value), 8)
                with jit(lazy_comparison, backend=backend, schedule=schedule) as function:
                    for x in (-1, 0, 1, 8):
                        self.assertEqual(bool(function(np.array(x, 'i4'), np.array(7, 'i4'))), 0 < x < x+1 <= 7)
                print('NATIVE_RANGE_CONTROL_PASS', backend, schedule.matrix_engine, flush=True)


if __name__ == '__main__': unittest.main()
