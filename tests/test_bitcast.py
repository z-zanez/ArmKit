"""Representation conversion is distinct from arithmetic conversion."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit, kernel, load_function, reduce
from aks.ir import Tensor
from aks.runtime import Compiler
from aks.types import DType, TensorType
from test_auto_schedule import TARGET, offline_compiler


@kernel
def representations(x, destination):
    encoded = x.bitcast(destination)
    return encoded, encoded.bitcast(x.dtype)


@kernel
def clear_sign(x):
    return (x.bitcast('i32') & 2147483647).bitcast('f32')


@kernel
def flip_sign(x, count):
    value = x
    for i in range(count):
        value = (value.bitcast('i32') ^ -2147483648).bitcast('f32')
    return value


@kernel
def combine_bits(a, b):
    return (a.bitcast('i32') ^ b.bitcast('i32')).bitcast('f32')


@kernel
def checksum_bits(x):
    return reduce(x, -1, combine_bits)


PAIRS = (('f32', 'i32'), ('i32', 'f32'), ('i8', 'u8'), ('u8', 'i8'))


def values(dtype):
    if dtype in {'i8', 'u8'}:
        return np.arange(256, dtype='u1').view(DType(dtype).numpy_name)
    boundaries = np.array([0, 0x80000000, 1, 0x80000001, 0x007fffff,
        0x00800000, 0x3f800000, 0x7f7fffff, 0x7f800000, 0xff800000,
        0x7fc12345, 0xffc12345, 0x7f812345, 0xff812345, 0xffffffff], dtype='u4')
    random = np.random.default_rng(37).integers(0, 2**32, 509, dtype='u4')
    return np.concatenate((boundaries, random)).view(DType(dtype).numpy_name)


def assert_bits(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertEqual(actual.tobytes(order='C'), expected.tobytes(order='C'))


class BitcastTests(unittest.TestCase):
    def test_reference_serialization_shapes_and_special_bits(self):
        for source, destination in PAIRS:
            data = values(source)
            for x in (data, data[::-1], data[:0], data[:1].reshape(()),
                      np.resize(data, (3, 19)).T):
                graph = representations.trace(input_tensor('x', x.shape, source), destination)
                for candidate in (graph, Kernel.from_json(graph.to_json())):
                    encoded, recovered = candidate.interpret(x=x)
                    assert_bits(self, encoded, x.view(DType(destination).numpy_name))
                    assert_bits(self, recovered, x)

    def test_conversion_is_not_reinterpretation(self):
        x = input_tensor('x', (1,))
        graph = Kernel('cast_difference', (x.bitcast('i32'),
            x.cast('i32', rounding='trunc', saturate=True)))
        encoded, converted = graph.interpret(x=np.array([1.], 'f4'))
        self.assertEqual(int(encoded[0]), 1065353216)
        self.assertEqual(int(converted[0]), 1)

    def test_partition_and_custom_combiner(self):
        from aks.partition import partition
        x = values('f32')[::-1]
        graph = clear_sign.trace(input_tensor('x', x.shape))
        plan = partition(graph, Schedule(threads=2, task_rows=19))
        actual = np.empty_like(x)
        for task in plan.tasks:
            plan.output_view(actual, task)[...] = task.kernel.interpret(**task.bind(dict(x=x)))[0]
        assert_bits(self, actual, (x.view('u4') & np.uint32(0x7fffffff)).view('f4'))
        matrix = np.resize(x, (3, 7))
        graph = checksum_bits.trace(input_tensor('x', matrix.shape))
        expected = np.bitwise_xor.reduce(matrix.view('u4'), axis=-1).view('f4')
        assert_bits(self, graph.interpret(x=matrix)[0], expected)

    def test_invalid_types_and_forged_ir(self):
        for source in DType:
            operand = input_tensor('x', (19,), source)
            for destination in DType:
                valid = source != DType.BOOL and (source == destination or (source, destination) in PAIRS)
                if valid:
                    result = operand.bitcast(destination)
                    if source == destination: self.assertIs(result, operand)
                else:
                    with self.assertRaises(TypeError): operand.bitcast(destination)
        x = input_tensor('x', (19,), 'f32')
        with self.assertRaises(ValueError):
            Kernel('bad', Tensor('bitcast', TensorType((19,), 'i32'), (x,), (('rounding', 'trunc'),)))
        encoded = json.loads(Kernel('bits', x.bitcast('i32')).to_json())
        encoded['nodes'][-1]['type']['shape'] = [20]
        with self.assertRaises(ValueError): Kernel.from_json(json.dumps(encoded))

    def test_shared_scalar_and_sve_lowering(self):
        compiler = offline_compiler()
        for source, destination in PAIRS:
            graph = representations.trace(input_tensor('x', (3, 19), source), destination)
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                for backend in ('c', 'llvm'):
                    text, _, _ = compiler._source(graph, backend, schedule, TARGET)
                    if backend == 'llvm':
                        from llvmlite import binding
                        binding.parse_assembly(text).verify()
                    elif schedule.matrix_engine == 'scalar':
                        self.assertIn('__builtin_memcpy', text)
        graph = clear_sign.trace(input_tensor('x', (19,)))
        with self.assertRaisesRegex(NotImplementedError, 'strict'):
            compiler._source(graph, 'llvm', Schedule(math_mode='fast'), TARGET)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 execution required')
class NativeBitcastTests(unittest.TestCase):
    def test_parallel_and_custom_combiner(self):
        from aks.pool import NativePool
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'bitcast-composition'
            compiler = Compiler(cache_dir=root / 'cache')
            data = np.resize(values('f32'), (3, 7))[:, ::-1]
            expected = np.bitwise_xor.reduce(data.view('u4'), axis=-1).view('f4')
            for backend in ('c', 'llvm'):
                with jit(checksum_bits, compiler=compiler, backend=backend) as function:
                    assert_bits(self, function(data), expected)
                with NativePool(2, compiler=compiler) as pool:
                    schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1), threads=2, task_rows=1)
                    with jit(clear_sign, compiler=compiler, backend=backend, pool=pool, schedule=schedule) as function:
                        with function.prepare(data) as call:
                            assert_bits(self, call(), (data.view('u4') & np.uint32(0x7fffffff)).view('f4'))
                            call.export(root / backend)
                    with patch('aks.runtime.Toolchain.discover', side_effect=AssertionError('compiler disabled')):
                        with load_function(root / backend) as restored:
                            assert_bits(self, restored(data), (data.view('u4') & np.uint32(0x7fffffff)).view('f4'))

    def test_scalar_sve_source_replay_and_exports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'bitcast'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root / 'cache')
            schedules = (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1)))
            for backend in ('llvm', 'c'):
                for schedule in schedules:
                    for source, destination in PAIRS:
                        data = values(source)
                        for index, x in enumerate((data[::-1], np.resize(data, (3, 19)).T,
                                                   data[:0], data[:1].reshape(()))):
                            name = f'{backend}-{schedule.matrix_engine}-{source}-{index}'
                            original = x.copy()
                            with jit(representations, compiler=compiler, backend=backend, schedule=schedule) as function:
                                with function.prepare(x, destination) as call:
                                    for _ in range(2):
                                        encoded, recovered = call()
                                        assert_bits(self, encoded, x.view(DType(destination).numpy_name))
                                        assert_bits(self, recovered, x)
                                        assert_bits(self, x, original)
                                        x[...] = original[::-1] if original.ndim else original
                                        original = x.copy()
                                    call.export(root / name)
                            with patch('aks.runtime.Toolchain.discover', side_effect=AssertionError('compiler disabled')):
                                with load_function(root / name) as restored:
                                    encoded, recovered = restored(x, destination)
                                    assert_bits(self, encoded, x.view(DType(destination).numpy_name))
                                    assert_bits(self, recovered, x)

    def test_bitwise_fusion_and_runtime_control(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'bitcast-control'
            compiler = Compiler(cache_dir=root)
            data = values('f32')[::-1]
            expected = (data.view('u4') & np.uint32(0x7fffffff)).view('f4')
            for backend in ('c', 'llvm'):
                for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                    with jit(clear_sign, compiler=compiler, backend=backend, schedule=schedule) as function:
                        assert_bits(self, function(data), expected)
                    with jit(flip_sign, compiler=compiler, backend=backend, schedule=schedule) as function:
                        for count in (0, 1, 2, 3):
                            wanted = (data.view('u4') ^ np.uint32(0x80000000 if count % 2 else 0)).view('f4')
                            assert_bits(self, function(data, np.array(count, 'i4')), wanted)


if __name__ == '__main__':
    unittest.main()
