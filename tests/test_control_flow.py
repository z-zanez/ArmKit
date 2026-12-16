import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, for_loop, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from aks.partition import partition


def coupled_kernel(shape):
    x = input_tensor('x', shape)
    y = input_tensor('y', shape)
    count = input_tensor('count', (), 'i32')
    result = for_loop(count, (x, x + 1),
                      lambda i, a, b, delta: (b, a + b + delta + i.cast('f32')), captures=(y,))
    return Kernel('coupled_loop', result)


def coupled_reference(x, y, count):
    a, b = x.copy(), x + 1
    for i in range(max(count, 0)): a, b = b, a + b + y + np.float32(i)
    return a, b


def walk(body):
    for instruction in body:
        yield instruction
        yield from walk(instruction.body)


class ControlFlowTests(unittest.TestCase):
    def test_simultaneous_state_captures_and_iteration(self):
        values = np.arange(15, dtype='f4').reshape(3, 5)
        delta = values / 8
        kernel = coupled_kernel(values.shape)
        for count in (-7, 0, 1, 2, 7):
            outputs = kernel.interpret(x=values, y=delta, count=np.array(count, 'i4'))
            for result, expected in zip(outputs, coupled_reference(values, delta, count)):
                np.testing.assert_array_equal(result, expected)
                self.assertFalse(np.shares_memory(result, values))

    def test_symbolic_serialization_and_nested_regions(self):
        x = input_tensor('x', ('M', 'N'))
        def outer(i, state):
            return for_loop(3, state, lambda j, s, index: s + (j + index).cast('f32'), captures=(i,))
        result = for_loop(2, x, outer)
        result = for_loop(1, result, outer)
        kernel = Kernel('nested', result)
        restored = Kernel.from_json(kernel.to_json())
        self.assertEqual(restored.digest, kernel.digest)
        values = np.arange(15, dtype='f4').reshape(3, 5)
        np.testing.assert_array_equal(restored.interpret(x=values)[0], values + 12)
        self.assertTrue(restored.specialize({'M': 3, 'N': 5}).is_concrete)

    def test_types_empty_shapes_and_boolean_state(self):
        for dtype, storage in (('i8', 'i1'), ('u8', 'u1'), ('i32', 'i4'), ('f16', 'f2'), ('f32', 'f4'), ('f64', 'f8')):
            x = input_tensor('x', (3, 0), dtype)
            kernel = Kernel('empty', for_loop(4, x, lambda i, s: s + 1))
            self.assertEqual(kernel.interpret(x=np.empty((3, 0), storage))[0].shape, (3, 0))
            self.assertEqual(lower(kernel).workspace_bytes, 0)
        mask = input_tensor('mask', (3,), 'bool')
        kernel = Kernel('toggle', for_loop(3, mask, lambda i, s: ~s))
        np.testing.assert_array_equal(kernel.interpret(mask=np.array([True, False, True]))[0], [False, True, False])

    def test_zero_iterations_skip_body_and_example_specializes(self):
        from examples.iterative_normalization import make_kernel
        x = input_tensor('x', (3,))
        kernel = Kernel('no_body', for_loop(0, x, lambda i, s: s / s))
        with np.errstate(divide='raise', invalid='raise'):
            np.testing.assert_array_equal(kernel.interpret(x=np.zeros(3, 'f4'))[0], np.zeros(3, 'f4'))
        kernel = make_kernel().specialize({'B': 3, 'N': 19})
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 16, 1)), target)
        for emitter in (ArmCEmitter, ArmLLVMEmitter): self.assertNotIn('cblas', emitter().emit(program))

    def test_invalid_regions_and_serialized_tampering(self):
        x, y = input_tensor('x', (3,)), input_tensor('y', (3,))
        for count in (True, 1.5, input_tensor('count', (1,), 'i32'), input_tensor('count', (), 'f32')):
            with self.assertRaises((TypeError, ValueError)): for_loop(count, x, lambda i, s: s)
        with self.assertRaisesRegex(ValueError, 'undeclared'): for_loop(2, x, lambda i, s: s + y)
        with self.assertRaisesRegex(TypeError, 'preserve'): for_loop(2, x, lambda i, s: s.sum())
        with self.assertRaisesRegex(TypeError, 'preserve'): for_loop(2, x, lambda i, s: s.cast('f64'))
        with self.assertRaisesRegex(TypeError, 'preserve'): for_loop(2, (x, y), lambda i, a, b: a)
        with self.assertRaises(TypeError): for_loop(2, (), lambda i: x)
        with self.assertRaisesRegex(TypeError, 'initial state'): for_loop(2, 1, lambda i, s: s)
        with self.assertRaisesRegex(TypeError, 'explicit tuple/list'):
            for_loop(2, x, lambda i, s, c: s + c, captures=y)
        kernel = Kernel('valid', for_loop(2, x, lambda i, s: s + 1))
        for key, value in (('state_count', True), ('output_index', 2), ('body', '{}'), ('unknown', 1)):
            data = json.loads(kernel.to_json())
            data['nodes'][-1]['attrs'][key] = value
            with self.assertRaises((TypeError, ValueError, KeyError)): Kernel.from_json(json.dumps(data))
        with self.assertRaisesRegex(NotImplementedError, 'stateful loops'):
            lower(kernel, Schedule(math_mode='fast'))
        with self.assertRaisesRegex(NotImplementedError, 'dependency'):
            partition(kernel, Schedule(threads=2))

    def test_loop_body_does_not_unroll_with_trip_count(self):
        counts = []
        for iterations in (2, 2000):
            x = input_tensor('x', (5,))
            outputs = for_loop(iterations, (x, x + 1), lambda i, a, b: (b, a + b))
            program = lower(Kernel('loops', (outputs[0], outputs[1], outputs[0] + outputs[1])))
            counts.append(len(list(walk(program.body))))
            self.assertEqual(sum(ins.op == 'for' and hasattr(ins.attrs['extent'], 'name')
                                 for ins in walk(program.body)), 1)
            self.assertEqual(program.workspace_bytes, 128)
        self.assertEqual(*counts)

    def test_composition_lowering_and_nested_c_helpers(self):
        x = input_tensor('x', (3, 17))
        def body(i, state):
            prefix = state.cumsum(1)
            return (prefix / (prefix.max(1, keepdims=True) + 1)).cast('bf16').cast('f32')
        kernel = Kernel('composed', for_loop(2, x, body).cast('i8', rounding='nearest_even', saturate=True))
        programs = [(lower(kernel), (CEmitter, LLVMEmitter))]
        for bits in (128, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            programs.append((lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, bits // 32, 1)), target),
                             (ArmCEmitter, ArmLLVMEmitter)))
        for program, emitters in programs:
            for emitter in emitters: self.assertNotIn('cblas', emitter().emit(program))
        source = CEmitter().emit(programs[0][0])
        self.assertIn('static inline float aks_maximum_f32', source)
        self.assertIn('static inline uint16_t aks_bf16_encode', source)
        self.assertIn('static double aks_sat_integer', source)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeControlFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'control-flow'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def schedules(self):
        yield Schedule()
        yield Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1))

    def test_runtime_count_simultaneous_state_views_guards_and_replay(self):
        x = np.arange(3 * 38, dtype='f4').reshape(3, 38)[:, ::-2]
        y = x / 8
        count = np.array(0, 'i4')
        kernel = coupled_kernel(x.shape)
        for backend in ('llvm', 'c'):
            for schedule in self.schedules():
                executable = self.compiler.build(kernel, backend=backend, schedule=schedule)
                buffers = [np.full(x.size + 32, 12345, 'f4') for _ in range(2)]
                outputs = tuple(b[16:-16].reshape(x.shape) for b in buffers)
                scratch = np.full(executable.workspace_bytes + 128, 165, 'u1')
                call = executable.prepare(x=x, y=y, count=count, outputs=outputs, workspace=scratch[64:-64])
                for steps in (-3, 0, 1, 2, 7):
                    count[...] = steps
                    for array in outputs: array.fill(12345)
                    call()
                    for result, expected in zip(outputs, coupled_reference(x, y, steps)):
                        np.testing.assert_array_equal(result, expected)
                    for buffer in buffers:
                        np.testing.assert_array_equal(buffer[:16], 12345)
                        np.testing.assert_array_equal(buffer[-16:], 12345)
                    np.testing.assert_array_equal(scratch[:64], 165)
                    np.testing.assert_array_equal(scratch[-64:], 165)

    def test_nested_loops_and_repeated_body_scope(self):
        x = input_tensor('x', (3, 19))
        def body(i, s):
            return for_loop(2, s, lambda j, t, outer: t + j.cast('f32') + outer.cast('f32'), captures=(i,))
        a = for_loop(3, x, body)
        b = for_loop(2, a, body)
        kernel = Kernel('nested_scopes', (a, b))
        values = np.arange(57, dtype='f4').reshape(3, 19)
        for backend in ('llvm', 'c'):
            for schedule in self.schedules():
                executable = self.compiler.build(kernel, backend=backend, schedule=schedule)
                first, second = executable(x=values)
                np.testing.assert_array_equal(first, values + 9)
                np.testing.assert_array_equal(second, values + 13)

    def test_scan_reduction_views_and_bundle(self):
        from aks import OperatorBundle, export_bundle
        x = input_tensor('x', (3, 19))
        def body(i, s):
            prefix = (s[:, ::-1] + 1).cumsum(1)
            return prefix / (prefix.max(1, keepdims=True) + 1)
        kernel = Kernel('loop_scan', for_loop(3, x, body))
        values = (np.arange(57, dtype='f4').reshape(3, 19) % 7) / 8
        expected = values.copy()
        for _ in range(3):
            prefix = np.cumsum(expected[:, ::-1] + 1, axis=1, dtype='f4')
            expected = prefix / (prefix.max(axis=1, keepdims=True) + 1)
        for backend in ('llvm', 'c'):
            for schedule in self.schedules():
                executable = self.compiler.build(kernel, backend=backend, schedule=schedule)
                np.testing.assert_array_equal(executable(x=values)[0], expected)
                path = self.root / ('bundle-' + backend + schedule.matrix_engine)
                export_bundle(executable, path)
                prepared = OperatorBundle(path).load().prepare(x=values)
                np.testing.assert_array_equal(prepared()[0], expected)

    def test_mixed_state_types_and_loop_rounding(self):
        from aks import bfloat16_dtype
        types = [('i8', 'i1'), ('u8', 'u1'), ('i32', 'i4'), ('f16', 'f2'), ('bf16', bfloat16_dtype()), ('f32', 'f4')]
        for dtype, storage in types:
            x = input_tensor('x', (17,), dtype)
            mask = input_tensor('mask', (3,), 'bool')
            kernel = Kernel('mixed_loop', for_loop(3, (x, mask), lambda i, s, m: (s + 1, ~m)))
            initial = np.full(17, 127 if dtype == 'i8' else (256 if dtype == 'bf16' else 2048 if dtype == 'f16' else 1), storage)
            expected = initial.copy()
            with np.errstate(over='ignore'):
                for _ in range(3):
                    expected = (expected.astype('f4') + 1).astype(storage) if dtype in ('f16', 'bf16') else np.add(expected, 1, dtype=storage)
            bits = np.array([True, False, True])
            for backend in ('llvm', 'c'):
                for schedule in self.schedules():
                    executable = self.compiler.build(kernel, backend=backend, schedule=schedule)
                    actual, toggled = executable(x=initial, mask=bits)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(toggled, ~bits)

    def test_scalar_matrix_state_and_internal_conversion_helpers(self):
        from aks import bfloat16_dtype
        x, y = input_tensor('x', (3, 3)), input_tensor('y', (3, 3))
        def body(i, s, matrix):
            product = s @ matrix
            value = product / (product.max(1, keepdims=True) + 1)
            return value.cast('bf16').cast('f32').cast('i8', rounding='nearest_even', saturate=True).cast('f32')
        kernel = Kernel('matrix_loop', for_loop(2, x, body, captures=(y,)))
        values = np.arange(9, dtype='f4').reshape(3, 3)
        matrix = np.eye(3, dtype='f4')
        expected = values.copy()
        for _ in range(2):
            product = expected @ matrix
            value = product / (product.max(axis=1, keepdims=True) + 1)
            expected = np.rint(value.astype(bfloat16_dtype()).astype('f4')).astype('f4')
        double = input_tensor('x', (3,), 'f64')
        double_kernel = Kernel('double_loop', for_loop(3, double, lambda i, s: s + 2. ** -40))
        for backend in ('llvm', 'c'):
            executable = self.compiler.build(kernel, backend=backend)
            np.testing.assert_array_equal(executable(x=values, y=matrix)[0], expected)
            executable = self.compiler.build(double_kernel, backend=backend)
            np.testing.assert_array_equal(executable(x=np.ones(3, 'f8'))[0], np.ones(3, 'f8') + 3 * 2. ** -40)


if __name__ == '__main__': unittest.main()
