"""Integer unary source operations use existing, defined fixed-width lowering."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit, kernel, load_function
from aks.runtime import Compiler
from test_auto_schedule import TARGET, offline_compiler


@kernel
def unary_values(x):
    return abs(x), x.abs(), -x


def samples(dtype):
    storage = {'i8': 'i1', 'u8': 'u1', 'i32': 'i4'}[dtype]
    info = np.iinfo(storage)
    if info.bits == 8:
        return np.arange(info.min, info.max + 1, dtype=storage)
    return np.array([info.min, info.min + 1, -65537, -255, -1, 0, 1, 255,
                     65537, info.max - 1, info.max], dtype=storage)


def reference(values):
    info = np.iinfo(values.dtype)
    modulus = 1 << info.bits

    def wrap(value):
        value %= modulus
        return value - modulus if value > info.max else value

    magnitude = np.array([wrap(abs(int(v))) for v in values.flat], values.dtype).reshape(values.shape)
    negative = np.array([wrap(-int(v)) for v in values.flat], values.dtype).reshape(values.shape)
    return magnitude, magnitude.copy(), negative


class IntegerUnaryTests(unittest.TestCase):
    def test_full_byte_domains_int32_boundaries_and_serialization(self):
        for dtype in ('i8', 'u8', 'i32'):
            data = samples(dtype)
            for values in (data, data[::-1], data[:0], data[:1].reshape(())):
                graph = unary_values.trace(input_tensor('x', values.shape, dtype))
                for candidate in (graph, Kernel.from_json(graph.to_json())):
                    for actual, expected in zip(candidate.interpret(x=values), reference(values)):
                        np.testing.assert_array_equal(actual, expected)
                        self.assertEqual(actual.dtype, values.dtype)

    def test_floating_ir_unchanged_and_boolean_rejected(self):
        for dtype in ('f16', 'bf16', 'f32', 'f64'):
            x = input_tensor('x', (19,), dtype)
            self.assertEqual(abs(x).op, 'abs')
            self.assertEqual((-x).op, 'mul')
            self.assertEqual((-x).args[1].attr('value'), -1.)
        x = input_tensor('x', (3,), 'bool')
        with self.assertRaises(TypeError):
            abs(x)
        with self.assertRaises(TypeError):
            -x

    def test_uses_existing_operations_and_both_emitters(self):
        compiler = offline_compiler()
        for dtype in ('i8', 'u8', 'i32'):
            graph = unary_values.trace(input_tensor('x', (3, 19), dtype))
            self.assertTrue({node.op for node in graph.nodes} <= {'input', 'constant', 'lt', 'select', 'mul', 'sub'})
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                for backend in ('c', 'llvm'):
                    source, _, _ = compiler._source(graph, backend, schedule, TARGET)
                    self.assertTrue(source)
                    if backend == 'llvm':
                        from llvmlite import binding
                        binding.parse_assembly(source).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 execution required')
class NativeIntegerUnaryTests(unittest.TestCase):
    def test_source_replay_and_compiler_free_deployment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'integer-unary'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root / 'cache')
            for backend in ('c', 'llvm'):
                for dtype in ('i8', 'u8', 'i32'):
                    data = samples(dtype)
                    for shape in ((data.size,), (3, 19), (0,), ()):
                        values = np.resize(data, shape)
                        if values.ndim:
                            values = values[..., ::-1]
                        original = values.copy()
                        name = backend + '-' + dtype + '-' + str(len(shape)) + '-' + str(values.size)
                        destination = root / name
                        with jit(unary_values, compiler=compiler, backend=backend) as function:
                            with function.prepare(values) as call:
                                for actual, expected in zip(call(), reference(values)):
                                    np.testing.assert_array_equal(actual, expected)
                                np.testing.assert_array_equal(values, original)
                                call.export(destination)
                                values[...] = data[-1]
                                for actual, expected in zip(call(), reference(values)):
                                    np.testing.assert_array_equal(actual, expected)
                        values[...] = data[0]
                        with patch('aks.runtime.Toolchain.discover', side_effect=AssertionError('unexpected compiler')):
                            with load_function(destination) as loaded:
                                for actual, expected in zip(loaded(values), reference(values)):
                                    np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()
