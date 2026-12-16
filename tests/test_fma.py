"""Explicit single-rounding arithmetic across source, scalar, SVE and SME."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import aks
from aks import Buffer, Kernel, Schedule, arange, fma, input_tensor, jit, kernel, load, load_function, program_id, store
from aks.fma_reference import reference_fma
from aks.runtime import Compiler
from test_auto_schedule import TARGET, offline_compiler


@kernel
def multiply_add(a, b, c):
    return fma(a, b, c)


@kernel
def rounding_pair(a, b, c):
    return fma(a, b, c), a*b+c


@kernel
def polynomial(x, count):
    value = x
    for i in range(count):
        value = value.fma(x, 0.125)
    return value


@kernel
def matrix_epilogue(a, b, scale, bias):
    return aks.fma(a @ b, scale, bias)


@kernel
def block_update(x: Buffer, y: Buffer, block=32):
    index = program_id(0) * block + arange(block)
    value = load(x, index, mask=index < x.shape[0], other=0)
    store(y, index, fma(value, value, 0.125), mask=index < y.shape[0])


def assert_bits(test, actual, expected):
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertEqual(actual.shape, expected.shape)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(expected)
    code = 'u4' if actual.dtype.itemsize == 4 else 'u8'
    np.testing.assert_array_equal(actual[valid].view(code), expected[valid].view(code))


def cases(dtype):
    dtype = np.dtype(dtype)
    info = np.finfo(dtype)
    epsilon = 2.0 ** (-13 if dtype.itemsize == 4 else -27)
    specials = [(1+epsilon, 1-epsilon, -1), (info.max, 2, -info.max),
                (info.smallest_subnormal, 0.5, info.smallest_subnormal),
                (-0.0, 1, -0.0), (-0.0, 1, 0.0), (0, -1, -0.0),
                (np.inf, 0, 2), (np.inf, 2, -np.inf), (2, 3, np.inf),
                (np.nan, 1, 2), (1, 2, -2), (1, 1, -1)]
    rng = np.random.default_rng(137)
    raw = np.frombuffer(rng.bytes(3 * 245 * dtype.itemsize), dtype=dtype).reshape(245, 3)
    values = np.concatenate((np.asarray(specials, dtype=dtype), raw), axis=0)
    return tuple(values[:, index].copy()[::-1] for index in range(3))


class FmaTests(unittest.TestCase):
    def test_known_single_rounding_and_special_values(self):
        for dtype, power in (('f4', -26), ('f8', -54)):
            a, b, c = (v[::-1][:12] for v in cases(dtype))
            actual = reference_fma(a, b, c)
            self.assertEqual(actual[0], 2.0**power * -1)
            self.assertEqual(actual[1], np.finfo(dtype).max)
            self.assertEqual(actual[2], 2*np.finfo(dtype).smallest_subnormal)
            np.testing.assert_array_equal(np.signbit(actual[3:6]), [True, False, True])
            self.assertTrue(np.isnan(actual[6:8]).all())
            self.assertTrue(np.isposinf(actual[8]))
            self.assertTrue(np.isnan(actual[9]))
            np.testing.assert_array_equal(actual[10:], [0, 0])
            with np.errstate(over='ignore', invalid='ignore'):
                self.assertEqual((a*b+c)[0], 0)

    def test_source_json_broadcast_and_validation(self):
        a, b, c = input_tensor('a', (7, 1)), input_tensor('b', (1, 19)), input_tensor('c', ())
        graph = multiply_add.trace(a, b, c)
        inputs = dict(a=np.arange(7, dtype='f4')[:, None], b=np.arange(19, dtype='f4')[None, :],
                      c=np.array(-0.125, 'f4'))
        for candidate in (graph, Kernel.from_json(graph.to_json())):
            assert_bits(self, candidate.interpret(**inputs)[0], reference_fma(**inputs))
        for dtype in ('i8', 'u8', 'i32', 'bool', 'f16', 'bf16'):
            with self.assertRaises(TypeError):
                input_tensor('bad', (1,), dtype).fma(1, 2)
        with self.assertRaises(TypeError): fma(1., 2., 3.)
        with self.assertRaises(TypeError): fma(a, input_tensor('d', (7, 1), 'f64'), c)
        with self.assertRaises(ValueError): fma(a, input_tensor('bad', (8, 2)), c)

    def test_scalar_vector_matrix_and_fast_mode_generation(self):
        compiler = offline_compiler()
        a = input_tensor('a', (19,))
        for backend in ('llvm', 'c'):
            for dtype in ('f32', 'f64'):
                x = input_tensor('x', (19,), dtype)
                graph = Kernel('fused', x.fma(x, 0.125))
                text = compiler._source(graph, backend, Schedule(), None)[0]
                self.assertIn('llvm.fma.' + dtype if backend == 'llvm' else '__builtin_fma', text)
                with self.assertRaisesRegex(NotImplementedError, 'single-rounding'):
                    compiler._source(graph, backend, Schedule(math_mode='fast'), None)
            for graph, schedule in (
                (Kernel('pointwise', a.fma(a, 0.125)), Schedule(matrix_engine='sve', tile=(1,32,1))),
                (Kernel('reduce_fma', a.fma(a, 0.125).sum()), Schedule(matrix_engine='sve', tile=(1,32,1))),
                (matrix_epilogue.trace(input_tensor('a',(17,19)), input_tensor('b',(19,35)),
                    input_tensor('scale',()), input_tensor('bias',(35,))), Schedule(matrix_engine='sme'))):
                text = compiler._source(graph, backend, schedule, TARGET)[0]
                self.assertIn('fmla' if backend == 'llvm' or schedule.matrix_engine == 'sme' else 'svmla', text)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated LX2 compiler and SME')
class NativeFmaTests(unittest.TestCase):
    def test_special_bits_strides_shapes_replay_and_exports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'fma'
            compiler = Compiler(cache_dir=root/'cache')
            evidence = []
            for backend in ('llvm', 'c'):
                for dtype in ('f4', 'f8'):
                    schedules = [Schedule()]
                    if dtype == 'f4': schedules += [Schedule(matrix_engine='sve', tile=(1,32,1))]
                    for schedule in schedules:
                        for case in ('vector', 'matrix', 'scalar', 'empty'):
                            data = cases(dtype)
                            if case == 'matrix': data = tuple(np.resize(v, (37,7)).T for v in data)
                            if case == 'scalar': data = tuple(v[-1:].reshape(()) for v in data)
                            if case == 'empty': data = tuple(v[:0] for v in data)
                            name = f'{backend}-{dtype}-{schedule.matrix_engine}-{case}'
                            expected = reference_fma(*data)
                            with jit(multiply_add, compiler=compiler, backend=backend, schedule=schedule) as function:
                                with function.prepare(*data) as call:
                                    assert_bits(self, call(), expected)
                                    data[2][...] = -data[2]
                                    expected = reference_fma(*data)
                                    assert_bits(self, call(), expected)
                                    call.export(root/name)
                            with patch('aks.runtime.Toolchain.discover', side_effect=AssertionError('compiler disabled')):
                                with load_function(root/name) as loaded:
                                    assert_bits(self, loaded(*data), expected)
                            evidence.append(name)
            (root/'cases.json').write_text(json.dumps(evidence, indent=2)+'\n')

    def test_default_control_parallel_grid_and_matrix_epilogue(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'fma-composition'
            compiler = Compiler(cache_dir=root/'cache')
            for backend in ('llvm', 'c'):
                x = np.arange(113, dtype='f4')[::-1] / 256
                expected = x.copy()
                for _ in range(3): expected = reference_fma(expected, x, np.array(.125,'f4'))
                for schedule in (None, Schedule(matrix_engine='sve', tile=(1,32,1))):
                    with jit(polynomial, compiler=compiler, backend=backend, schedule=schedule) as function:
                        assert_bits(self, function(x, np.array(3,'i4')), expected)
                with jit(multiply_add, compiler=compiler, backend=backend,
                         schedule=Schedule(matrix_engine='sve', tile=(1,32,1), threads=2, task_rows=32)) as function:
                    assert_bits(self, function(x,x,np.array(.125,'f4')),
                                reference_fma(x,x,np.array(.125,'f4')))
                with jit(block_update, compiler=compiler, backend=backend) as function:
                    y = np.empty_like(x)
                    function[(4,)](x, y)
                    assert_bits(self, y, reference_fma(x,x,np.array(.125,'f4')))
                a = np.arange(17*19, dtype='f4').reshape(17,19)[:,::-1] / 64
                b = np.arange(19*35, dtype='f4').reshape(19,35) / 128
                scale, bias = np.array(.5,'f4'), np.arange(35,dtype='f4')/8
                expected = reference_fma(a@b,scale,bias)
                with jit(matrix_epilogue, compiler=compiler, backend=backend,
                         schedule=Schedule(matrix_engine='sme')) as function:
                    assert_bits(self, function(a,b,scale,bias), expected)

    def test_machine_instructions_and_ordinary_rounding(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'fma-instructions'
            compiler = Compiler(cache_dir=root/'cache')
            objdump = Path(compiler.identity['compiler']).with_name('llvm-objdump')
            for backend in ('llvm', 'c'):
                for dtype in ('f4', 'f8'):
                    epsilon = 2.0 ** (-13 if dtype == 'f4' else -27)
                    a, b, c = (np.full(19,v,dtype=dtype) for v in (1+epsilon,1-epsilon,-1))
                    with jit(rounding_pair, compiler=compiler, backend=backend) as function:
                        fused, ordinary = function(a,b,c)
                        assert_bits(self, fused, reference_fma(a,b,c))
                        np.testing.assert_array_equal(ordinary, np.zeros_like(a))
                graph = multiply_add.trace(*(input_tensor(name,(37,)) for name in ('a','b','c')))
                for schedule in (Schedule(), Schedule(matrix_engine='sve',tile=(1,32,1))):
                    artifact = compiler.compile(graph,backend=backend,schedule=schedule,target=TARGET)
                    dumped = subprocess.run([str(objdump), '--disassemble-symbols=aks_kernel',
                        '--mattr=+sve,+sme', str(artifact.library)], capture_output=True, text=True, timeout=30)
                    self.assertEqual(dumped.returncode, 0, dumped.stderr)
                    self.assertRegex(dumped.stdout, r'\b(fmadd|fmla)\b')
                    if schedule.matrix_engine == 'sve':
                        self.assertRegex(dumped.stdout, r'\bfmla\s+z\d+\.s')
                    (root/f'{backend}-{schedule.matrix_engine}.asm').write_text(dumped.stdout)


if __name__ == '__main__':
    unittest.main()
