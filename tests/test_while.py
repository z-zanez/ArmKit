import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, cond, for_loop, input_tensor, while_loop
from aks.arm import lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from aks.partition import partition


def contraction_kernel():
    x = input_tensor('x', ('B', 'N'))
    limit = input_tensor('limit', ())
    result = while_loop(lambda s, threshold: s.abs().max(1).max() > threshold,
                        x, lambda s, threshold: s * .5, captures=(limit,))
    return Kernel('while_contraction', (result, result.sum(1)))


def nested_kernel():
    x = input_tensor('x', (3, 19))
    start, limit = input_tensor('start', (), 'i32'), input_tensor('limit', (), 'i32')
    def condition(i, state, end):
        return cond(i < end, lambda s: s.abs().max(1).max() > 0,
                    lambda s: (s.sum(1).sum() < 0) & (s.sum(1).sum() > 0), captures=(state,))
    def step(i, state, end):
        value = for_loop(2, state, lambda j, s: s + 1)
        value = while_loop(lambda s: s.max(1).max() > 16, value, lambda s: s * .5)
        return i + 1, value
    count, value = while_loop(condition, (start, x), step, captures=(limit,))
    result = cond(count > 0, lambda s: while_loop(lambda v: v.max(1).max() > 4,
                                               s, lambda v: v * .5),
                  lambda s: -s, captures=(value,))
    return Kernel('while_nested', (count, value, result))


def nested_reference(values, start, limit):
    count, value = start, values.copy()
    while count < limit and np.max(np.abs(value)) > 0:
        value = value + 2
        while value.max() > 16: value = value * .5
        count += 1
    result = value.copy() if count > 0 else -value
    if count > 0:
        while result.max() > 4: result = result * .5
    return np.array(count, 'i4'), value, result


class WhileTests(unittest.TestCase):
    def test_callbacks_trace_once_and_do_not_execute_on_replay(self):
        calls = []
        x = input_tensor('x', (), 'i32')
        def condition(state):
            calls.append('condition')
            return state < 3
        def body(state):
            calls.append('body')
            return state + 1
        kernel = Kernel('trace_once', while_loop(condition, x, body))
        self.assertEqual(calls, ['condition', 'body'])
        restored = Kernel.from_json(kernel.to_json())
        for start in (0, 1, 4):
            np.testing.assert_array_equal(restored.interpret(x=np.array(start, 'i4'))[0], max(start, 3))
        self.assertEqual(calls, ['condition', 'body'])

    def test_example_specializes_and_hidden_helpers_emit(self):
        from examples.adaptive_rescaling import make_kernel
        kernel = make_kernel().specialize({'B': 3, 'N': 19})
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 16, 1)), target)
        for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(program)
        x = input_tensor('x', (3, 19))
        start = input_tensor('start', (), 'i32')
        output = while_loop(lambda i, s: i < 3, (start, x),
            lambda i, s: (i + 1, (s.cast('bf16').cast('f32') + .25)
                .cast('i8', rounding='nearest_even', saturate=True).cast('f32')))
        source = CEmitter().emit(lower(Kernel('hidden_helpers', output)))
        self.assertIn('aks_bf16_encode', source)
        self.assertIn('aks_sat_integer', source)

    def test_simultaneous_heterogeneous_state_and_capture(self):
        start, limit = input_tensor('start', (), 'i32'), input_tensor('limit', (), 'i32')
        x, flag = input_tensor('x', (3,)), input_tensor('flag', (), 'bool')
        state = while_loop(lambda i, a, b, f, end: i < end, (start, x, x + 1, flag),
                           lambda i, a, b, f, end: (i + 1, b, a + b, ~f), captures=(limit,))
        kernel = Kernel('simultaneous', state)
        for stop in (-1, 0, 1, 4):
            values = np.arange(3, dtype='f4')
            a, b, f = values.copy(), values + 1, True
            for _ in range(max(stop, 0)): a, b, f = b, a + b, not f
            actual = kernel.interpret(start=np.array(0, 'i4'), x=values, flag=np.array(True), limit=np.array(stop, 'i4'))
            for value, expected in zip(actual, (max(stop, 0), a, b, f)):
                np.testing.assert_array_equal(value, expected)

    def test_zero_iterations_does_not_evaluate_body(self):
        x = input_tensor('x', (3,))
        kernel = Kernel('no_body', while_loop(lambda s: False, x, lambda s: s.sqrt()))
        with np.errstate(invalid='raise'):
            np.testing.assert_array_equal(kernel.interpret(x=-np.ones(3, 'f4'))[0], -np.ones(3, 'f4'))
        # A permanently true condition is representable, but intentionally not executed.
        program = lower(Kernel('unbounded', while_loop(lambda s: True, x, lambda s: s + 1)))
        self.assertEqual(sum(ins.op == 'while' for ins in program.body), 1)

    def test_symbolic_roundtrip_and_condition_recomputation(self):
        kernel = contraction_kernel()
        restored = Kernel.from_json(kernel.to_json())
        self.assertEqual(kernel.digest, restored.digest)
        values = np.arange(-28, 29, dtype='f4').reshape(3, 19)
        for bound in (32, 4, 1):
            arrays = dict(x=values, limit=np.array(bound, 'f4'))
            concrete = restored.bind(arrays)
            self.assertTrue(concrete.is_concrete)
            expected = values.copy()
            while np.max(np.abs(expected)) > bound: expected *= .5
            actual, summary = concrete.interpret(**arrays)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(summary, expected.sum(1))

    def test_nested_regions_and_loop_in_condition(self):
        values = np.arange(57, dtype='f4').reshape(3, 19)
        for start, end in ((0, 0), (0, 3), (1, 4)):
            actual = nested_kernel().interpret(x=values, start=np.array(start, 'i4'), limit=np.array(end, 'i4'))
            for a, e in zip(actual, nested_reference(values, start, end)): np.testing.assert_array_equal(a, e)
        x = input_tensor('x', (), 'i32')
        result = while_loop(lambda s: while_loop(lambda v: v < 3, s, lambda v: v + 1) < 5,
                            x, lambda s: s + 1)
        np.testing.assert_array_equal(Kernel('condition_loop', result).interpret(x=np.array(0, 'i4'))[0], 5)

    def test_invalid_regions_and_serialized_tampering(self):
        x = input_tensor('x', (3,))
        for condition in (lambda s: s, lambda s: s > 0, lambda s: 1, lambda s: (s > 0,)):
            with self.assertRaises((TypeError, ValueError)):
                while_loop(condition, x, lambda s: s)
        for initial in ((), 3, {'x': x}, (x, 0)):
            with self.assertRaises((TypeError, ValueError)):
                while_loop(lambda *s: False, initial, lambda *s: s)
        with self.assertRaisesRegex(TypeError, 'tuple/list'):
            while_loop(lambda s: False, x, lambda s: s, captures=x)
        with self.assertRaisesRegex(TypeError, 'callable'):
            while_loop(False, x, lambda s: s)
        for update in (lambda s: s.sum(), lambda s: s.cast('f64'), lambda s: (s, s)):
            with self.assertRaisesRegex(TypeError, 'preserve'):
                while_loop(lambda s: False, x, update)
        with self.assertRaisesRegex(ValueError, 'undeclared'):
            while_loop(lambda s: x.sum() > 0, x, lambda s: s)
        with self.assertRaisesRegex(ValueError, 'undeclared'):
            while_loop(lambda s: False, x, lambda s: x)
        kernel = Kernel('valid', while_loop(lambda s: s.max() > 0, x, lambda s: s - 1))
        for attr, value in (('state_count', True), ('state_count', 2), ('output_index', True),
                            ('output_index', 1), ('condition', '{}'), ('unknown', 0)):
            data = json.loads(kernel.to_json())
            data['nodes'][-1]['attrs'][attr] = value
            with self.assertRaises((TypeError, ValueError, KeyError)): Kernel.from_json(json.dumps(data))
        with self.assertRaisesRegex(NotImplementedError, 'stateful loops'): lower(kernel, Schedule(math_mode='fast'))
        with self.assertRaisesRegex(NotImplementedError, 'dependency'): partition(kernel, Schedule(threads=2))

    def test_shared_execution_emitters_and_empty_state(self):
        x = input_tensor('x', (3, 0))
        kernel = Kernel('empty', while_loop(lambda s: False, x, lambda s: s + 1))
        self.assertEqual(lower(kernel).workspace_bytes, 0)
        self.assertEqual(kernel.interpret(x=np.empty((3, 0), 'f4'))[0].shape, (3, 0))
        kernel = nested_kernel()
        programs = [(lower(kernel), (CEmitter, LLVMEmitter))]
        for bits in (128, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            programs.append((lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, bits // 32, 1)), target),
                             (ArmCEmitter, ArmLLVMEmitter)))
        for program, emitters in programs:
            self.assertEqual(sum(ins.op == 'while' for ins in program.body), 1)
            for emitter in emitters:
                source = emitter().emit(program)
                self.assertNotIn('cblas', source)
                self.assertTrue(source)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeWhileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'while'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def schedules(self, dtype='f32'):
        yield Schedule()
        if dtype != 'f64': yield Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1))

    def test_typed_state_zero_trip_and_prepared_replay(self):
        from aks import bfloat16_dtype
        for dtype, storage in (('i8', 'i1'), ('u8', 'u1'), ('i32', 'i4'), ('f16', 'f2'),
                               ('bf16', bfloat16_dtype()), ('f32', 'f4'), ('f64', 'f8'), ('bool', '?')):
            x = input_tensor('x', (17,), dtype)
            start, limit = input_tensor('start', (), 'i32'), input_tensor('limit', (), 'i32')
            delta = 2. ** -40 if dtype == 'f64' else 1
            result = while_loop(lambda i, s, end: i < end, (start, x),
                lambda i, s, end: (i + 1, ~s if dtype == 'bool' else s + delta), captures=(limit,))
            kernel = Kernel('while_types', result)
            initial = 127 if dtype == 'i8' else 255 if dtype == 'u8' else 2048 if dtype == 'f16' else 256 if dtype == 'bf16' else 1
            values, count = np.full(17, initial, storage), np.array(0, 'i4')
            for backend in ('llvm', 'c'):
                for schedule in self.schedules(dtype):
                    executable = self.compiler.build(kernel, backend=backend, schedule=schedule)
                    prepared = executable.prepare(x=values, start=np.array(0, 'i4'), limit=count)
                    for stop in (0, -1, 1, 3, 0):
                        count[...] = stop
                        expected = values.copy()
                        for _ in range(max(stop, 0)):
                            with np.errstate(over='ignore'):
                                if dtype == 'bool': expected = ~expected
                                elif dtype in ('f16', 'bf16'): expected = (expected.astype('f4') + delta).astype(storage)
                                else: expected = np.add(expected, delta, dtype=storage)
                        actual_count, actual = prepared()
                        np.testing.assert_array_equal(actual_count, max(stop, 0))
                        np.testing.assert_array_equal(actual, expected)

    def test_data_dependent_condition_workspace_and_aot(self):
        from aks import OperatorBundle, export_bundle
        values = np.arange(-57, 57, dtype='f4').reshape(3, 38)[:, ::-2]
        threshold = np.array(1, 'f4')
        kernel = contraction_kernel().bind(dict(x=values, limit=threshold))
        for backend in ('llvm', 'c'):
            for schedule in self.schedules():
                executable = self.compiler.build(kernel, backend=backend, schedule=schedule)
                directory = self.root / ('contraction-bundle-' + backend + schedule.matrix_engine)
                export_bundle(executable, directory)
                executable = OperatorBundle(directory).load()
                workspace = np.full(executable.workspace_bytes + 128, 165, 'u1')
                backing = [np.full(size + 32, 12345, 'f4') for size in (57, 3)]
                outputs = (backing[0][16:-16].reshape(3, 19), backing[1][16:-16])
                prepared = executable.prepare(x=values, limit=threshold, workspace=workspace[64:-64], outputs=outputs)
                for bound in (64, 4, 1, 64):
                    threshold[...] = bound
                    expected = values.copy()
                    while np.max(np.abs(expected)) > bound: expected *= .5
                    actual, summary = prepared()
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(summary, expected.sum(1))
                    for data in backing:
                        np.testing.assert_array_equal(data[:16], 12345)
                        np.testing.assert_array_equal(data[-16:], 12345)
                    np.testing.assert_array_equal(workspace[:64], 165)
                    np.testing.assert_array_equal(workspace[-64:], 165)

    def test_nested_regions_and_loop_in_condition(self):
        values = np.arange(57, dtype='f4').reshape(3, 19)
        for backend in ('llvm', 'c'):
            for schedule in self.schedules():
                executable = self.compiler.build(nested_kernel(), backend=backend, schedule=schedule)
                for start, end in ((0, 0), (0, 3), (1, 4)):
                    actual = executable(x=values, start=np.array(start, 'i4'), limit=np.array(end, 'i4'))
                    for a, e in zip(actual, nested_reference(values, start, end)): np.testing.assert_array_equal(a, e)
                x = input_tensor('x', (), 'i32')
                result = while_loop(lambda s: while_loop(lambda v: v < 3, s, lambda v: v + 1) < 5,
                                    x, lambda s: s + 1)
                scalar = self.compiler.build(Kernel('while_condition_loop', result), backend=backend, schedule=schedule)
                np.testing.assert_array_equal(scalar(x=np.array(0, 'i4'))[0], 5)

    def test_simultaneous_state_and_scalar_matrix_recurrence(self):
        x, y = input_tensor('x', (3, 19)), input_tensor('y', (3, 19))
        start, limit = input_tensor('start', (), 'i32'), input_tensor('limit', (), 'i32')
        result = while_loop(lambda i, a, b, end: i < end, (start, x, y),
                            lambda i, a, b, end: (i + 1, b, a + b), captures=(limit,))
        values = np.arange(57, dtype='f4').reshape(3, 19)
        for backend in ('llvm', 'c'):
            for schedule in self.schedules():
                executable = self.compiler.build(Kernel('while_simultaneous', result), backend=backend, schedule=schedule)
                actual = executable(x=values, y=values + 1, start=np.array(0, 'i4'), limit=np.array(4, 'i4'))
                a, b = values, values + 1
                for _ in range(4): a, b = b, a + b
                for value, expected in zip(actual, (4, a, b)): np.testing.assert_array_equal(value, expected)
            matrix, rhs = input_tensor('x', (2, 2)), input_tensor('rhs', (2, 2))
            matrix_result = while_loop(lambda i, s, r: i < 3, (start, matrix),
                                lambda i, s, r: (i + 1, s @ r), captures=(rhs,))
            executable = self.compiler.build(Kernel('while_matrix', matrix_result), backend=backend)
            rhs_value = np.array([[1, 1], [0, 1]], 'f4')
            actual = executable(x=np.eye(2, dtype='f4'), rhs=rhs_value, start=np.array(0, 'i4'))
            np.testing.assert_array_equal(actual[1], np.array([[1, 3], [0, 1]], 'f4'))

    def test_long_iterations_zero_special_values_and_hidden_helpers(self):
        from aks import bfloat16_dtype
        x, start = input_tensor('x', (3,), 'i32'), input_tensor('start', (), 'i32')
        result = while_loop(lambda i, s: i < 10001, (start, x), lambda i, s: (i + 1, s + 1))
        long_kernel = Kernel('while_long_count', result)
        real = input_tensor('x', (3, 19))
        zero_kernel = Kernel('while_zero', while_loop(lambda s: False, real, lambda s: s.sqrt()))
        converted = while_loop(lambda i, s: i < 3, (start, real),
            lambda i, s: (i + 1, (s.cast('bf16').cast('f32') + .25)
                .cast('i8', rounding='nearest_even', saturate=True).cast('f32')))
        helper_kernel = Kernel('while_helpers', converted)
        values = np.tile(np.array([-0., np.nan, -4., 0., 1.], 'f4'), 12)[:57].reshape(3, 19)
        conversion_input = (np.arange(57, dtype='f4').reshape(3, 19) - 28) / 4
        expected = conversion_input.copy()
        for _ in range(3):
            expected = np.clip(np.rint(expected.astype(bfloat16_dtype()).astype('f4') + .25), -128, 127).astype('i1').astype('f4')
        for backend in ('llvm', 'c'):
            for schedule in self.schedules():
                long = self.compiler.build(long_kernel, backend=backend, schedule=schedule)
                count, final = long(x=np.arange(3, dtype='i4'), start=np.array(0, 'i4'))
                np.testing.assert_array_equal(count, 10001)
                np.testing.assert_array_equal(final, np.arange(3, dtype='i4') + 10001)
                zero = self.compiler.build(zero_kernel, backend=backend, schedule=schedule)
                actual = zero(x=values)[0]
                np.testing.assert_array_equal(actual, values)
                np.testing.assert_array_equal(np.signbit(actual), np.signbit(values))
                helper = self.compiler.build(helper_kernel, backend=backend, schedule=schedule)
                np.testing.assert_array_equal(helper(x=conversion_input, start=np.array(0, 'i4'))[1], expected)


if __name__ == '__main__': unittest.main()
