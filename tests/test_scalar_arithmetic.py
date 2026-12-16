"""Python float arithmetic on integer tensors lowers like an explicit FP32 cast."""
from contextlib import ExitStack
import operator
import os
from pathlib import Path
import unittest

import numpy as np

from aks import DType, Kernel, input_tensor, jit, kernel


def implicit(x, count):
    value = x * .01
    for i in range(count):
        value = value + i * .125
    return value


def explicit(x, count):
    value = x.cast('f32') * .01
    for i in range(count):
        value = value + i.cast('f32') * .125
    return value


def arithmetic(x):
    return x + .125, .125 + x, x - .125, .125 - x, x * .125, .125 * x, x / .125, .125 / x


def cast_arithmetic(x):
    y = x.cast('f32')
    return y + .125, .125 + y, y - .125, .125 - y, y * .125, .125 * y, y / .125, .125 / y


OPS = (operator.add, operator.sub, operator.mul, operator.truediv)


def values(dtype):
    return np.array({'i8': [-128, -3, -1, 1, 7, 127],
                     'u8': [1, 2, 3, 7, 128, 255],
                     'i32': [-2147483648, -16777217, -3, 1, 16777217, 2147483647]}[dtype],
                    dtype=DType(dtype).numpy_name)


class ScalarArithmeticTests(unittest.TestCase):
    def test_arithmetic_roundtrip_and_explicit_equivalence(self):
        for dtype in ('i8', 'u8', 'i32'):
            data = values(dtype)
            x = input_tensor('x', data.shape, dtype)
            for op in OPS:
                for reverse in (False, True):
                    args = lambda value: (.125, value) if reverse else (value, .125)
                    result = Kernel('scalar_arithmetic', op(*args(x)))
                    expected = Kernel('scalar_arithmetic', op(*args(x.cast('f32'))))
                    self.assertEqual(result.outputs[0].dtype, DType.F32)
                    self.assertEqual(result.to_json(), expected.to_json())
                    restored = Kernel.from_json(result.to_json())
                    np.testing.assert_array_equal(restored.interpret(x=data)[0],
                                                  op(*args(data.astype('f4'))))

    def test_existing_types_and_rejections(self):
        for dtype in ('i8', 'u8', 'i32', 'f16', 'bf16', 'f32', 'f64'):
            x = input_tensor('x', (3,), dtype)
            self.assertEqual((x + 1).dtype, DType(dtype))
            if x.dtype.floating:
                self.assertEqual((x * .5).dtype, x.dtype)
            else:
                for op in (operator.lt, operator.and_, operator.floordiv, operator.mod):
                    with self.assertRaises((ValueError, TypeError)):
                        op(x, .5)
                with self.assertRaises(TypeError):
                    x + input_tensor('y', (3,), 'f32')
                for scalar in (float('inf'), float('nan'), 1e100):
                    with self.assertRaises(ValueError):
                        x * scalar
        with self.assertRaises((ValueError, TypeError)):
            input_tensor('flag', (3,), 'bool') + .5

    def test_source_loop_matches_explicit_graph(self):
        x = input_tensor('x', (17,), 'i32')
        count = input_tensor('count', (), 'i32')
        a, b = kernel(implicit).trace(x, count), kernel(explicit).trace(x, count)
        a, b = Kernel('same', a.outputs), Kernel('same', b.outputs)
        self.assertEqual(a.digest, b.digest)
        from aks import Schedule
        from aks.arm import lower_sve
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from test_auto_schedule import TARGET
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
        for emitter in (ArmCEmitter(), ArmLLVMEmitter()):
            self.assertEqual(emitter.emit(lower_sve(a, schedule, TARGET)),
                             emitter.emit(lower_sve(b, schedule, TARGET)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires LX2 native tests')
class NativeScalarArithmeticTests(unittest.TestCase):
    def test_native_source(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'scalar-arithmetic')
        for backend in ('llvm', 'c'):
            for dtype in ('i8', 'u8', 'i32'):
                x = np.resize(values(dtype), 67)
                count = np.array(0, 'i4')
                with ExitStack() as stack:
                    entries = [stack.enter_context(jit(fn, compiler=compiler, backend=backend))
                               for fn in (implicit, explicit)]
                    compiled = [entry.compile(x, count) for entry in entries]
                    self.assertEqual(compiled[0].workspace_bytes, compiled[1].workspace_bytes)
                    calls = [stack.enter_context(entry.prepare(x, count)) for entry in entries]
                    for trips in (0, 1, 3):
                        count[...] = trips
                        x[:] = np.roll(x, 1)
                        outputs = [call() for call in calls]
                        np.testing.assert_array_equal(outputs[0], outputs[1])
                        expected = x.astype('f4') * np.float32(.01)
                        for i in range(trips):
                            expected = expected + np.float32(i) * np.float32(.125)
                        np.testing.assert_allclose(outputs[0], expected, rtol=1e-6, atol=1e-7)

    def test_native_arithmetic_both_operand_orders(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'scalar-arithmetic')
        for backend in ('llvm', 'c'):
            for dtype in ('i8', 'u8', 'i32'):
                data = np.resize(values(dtype), 67)
                with jit(arithmetic, compiler=compiler, backend=backend) as a, \
                        jit(cast_arithmetic, compiler=compiler, backend=backend) as b:
                    for _ in range(2):
                        data[:] = np.roll(data, 1)
                        actual, expected = a(data), b(data)
                        for i, op in enumerate(OPS):
                            for reverse in (False, True):
                                index = 2*i + int(reverse)
                                wanted = op(.125, data.astype('f4')) if reverse else op(data.astype('f4'), .125)
                                np.testing.assert_array_equal(actual[index], expected[index])
                                np.testing.assert_allclose(actual[index], wanted, rtol=1e-6, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
