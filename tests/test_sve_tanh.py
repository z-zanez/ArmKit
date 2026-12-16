import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_math import TANH_BOUND, TANH_COEFFICIENTS
from test_sve_log import ordered_bits


def accuracy_inputs():
    rng = np.random.default_rng(527119)
    random = rng.integers(0, 2**32, 1_000_003, dtype='u4').view('f4')
    ordinary = np.linspace(-10, 10, 200_003, dtype='f4')
    boundaries = np.concatenate((np.array([2**-12, TANH_BOUND], 'f4'),
        ((np.arange(-26, 27) + .5) * np.log(2) / 2).astype('f4')))
    bits = boundaries.view('u4')
    near = np.concatenate([bits + i if i >= 0 else bits - (-i) for i in range(-8, 9)]).view('f4')
    special = np.array([0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff,
                        0x7f800000, 0xff800000, 0x7fc12345, 0x7f812345,
                        0xffc12345, 0xff812345], 'u4').view('f4')
    return np.concatenate((random, ordinary, near, -near, special))


def check_tanh(actual, values):
    with np.errstate(invalid='ignore'):
        expected = np.tanh(values.astype('f8')).astype('f4')
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(expected)
    np.testing.assert_array_equal(np.signbit(actual[valid]), np.signbit(expected[valid]))
    error = np.abs(ordered_bits(actual[valid]) - ordered_bits(expected[valid]))
    maximum = int(error.max(initial=0))
    if maximum > 4: raise AssertionError(f'tanh {maximum} ULP at {values[valid][error.argmax()]}')
    np.testing.assert_array_equal(actual[values == 0].view('u4'), values[values == 0].view('u4'))
    return maximum


class SVETanhTests(unittest.TestCase):
    def test_polynomial_accuracy(self):
        values = accuracy_inputs()
        def fma(a, b, c):
            return (np.asarray(a, 'f4').astype('f8') + np.asarray(b, 'f4').astype('f8') *
                    np.asarray(c, 'f4').astype('f8')).astype('f4')
        with np.errstate(invalid='ignore', over='ignore', under='ignore'):
            active = np.abs(values) < TANH_BOUND
            x = np.where(active, values, np.float32(0))
            j = np.rint(x * np.float32(float.fromhex('0x1.715476p+1')))
            f = fma(x + x, j, -float.fromhex('0x1.62e4p-1'))
            f = fma(f, j, -float.fromhex('0x1.7f7d1cp-20'))
            c = TANH_COEFFICIENTS
            p = fma(fma(c[1], f, c[2]), f * f, fma(c[3], f, c[4]))
            p = fma(c[0], f, p)
            p = fma(f, f * f, p)
            scale = np.exp2(j).astype('f4')
            q = fma(scale - np.float32(1), p, scale)
            y = q / (q + np.float32(2))
            y = np.where(active, y, np.copysign(np.float32(1), values))
            y = np.where(np.abs(values) < 2**-12, values, y)
            y = np.where(np.isnan(values), values + values, y)
        self.assertLessEqual(check_tanh(y, values), 4)

    def test_shared_emission_and_rejections(self):
        for bits in (128, 256, 512, 2048):
            t = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            s = Schedule(matrix_engine='sve', tile=(1, bits // 32, 1))
            for shape in ((), (0,), (17,), (3, 35)):
                x = input_tensor('x', shape)
                p = lower_sve(Kernel('tanh_expression', x.tanh()), s, t)
                for emitter in (VectorCEmitter, VectorLLVMEmitter):
                    code = emitter().emit(p)
                    self.assertNotIn('tanhf(', code)
                    self.assertNotIn('vstanh(', code)
                    if np.prod(shape, dtype=int): self.assertIn('Copyright (c) 2023-2026, Arm Limited.', code)
            for dtype in ('f16', 'bf16'):
                with self.assertRaisesRegex(NotImplementedError, 'explicit FP32'):
                    lower_sve(Kernel('half_tanh', input_tensor('x', (17,), dtype).tanh()), s, t)
            with self.assertRaises(NotImplementedError):
                lower_sve(Kernel('fast_tanh', x.tanh()),
                          Schedule(matrix_engine='sve', tile=(1, bits // 32, 1), math_mode='fast'), t)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SVE')
class NativeSVETanhTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'sve-tanh'
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def build(self, kernel, backend, **options):
        return self.compiler.build(kernel, backend=backend, target=self.target,
            schedule=Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1), **options))

    def test_accuracy_and_aot(self):
        from aks import export_bundle, OperatorBundle
        values = accuracy_inputs()
        kernel = Kernel('sve_tanh_accuracy', input_tensor('x', values.shape).tanh())
        for backend in ('llvm', 'c'):
            exe = self.build(kernel, backend)
            error = check_tanh(exe(x=values)[0], values)
            print('SVE_TANH_ACCURACY', backend, len(values), error, flush=True)
            path = self.root / ('aot-' + backend)
            export_bundle(exe, path)
            self.assertIn('MIT License', (path / 'licenses/sve-tanh.LICENSE').read_text())
            with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                check_tanh(OperatorBundle(path).load()(x=values)[0], values)

    def test_tails_strides_and_guards(self):
        for shape in ((), (0,), (1,), (15,), (17,), (3, 35)):
            size = int(np.prod(shape))
            values = np.linspace(-10, 10, max(1, size * 2), dtype='f4')[:size * 2:2][::-1].reshape(shape)
            kernel = Kernel('tanh_layout', input_tensor('x', shape).tanh())
            for backend in ('llvm', 'c'):
                for mode in ('masked', 'split-full'):
                    exe = self.build(kernel, backend, vector_loop=mode)
                    output = np.full(size + 32, 12345, 'f4')
                    work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                    for shift in (0, .5):
                        values[...] += shift
                        saved = values.copy()
                        actual = exe(x=values, outputs=(output[16:-16].reshape(shape),), workspace=work[64:-64])[0]
                        check_tanh(actual, values)
                        np.testing.assert_array_equal(values, saved)
                        np.testing.assert_array_equal(output[:16], 12345)
                        np.testing.assert_array_equal(output[-16:], 12345)
                        np.testing.assert_array_equal(work[:64], 165)
                        np.testing.assert_array_equal(work[-64:], 165)

    def test_composed_reduction_casts_and_parallel(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        rng = np.random.default_rng(451)
        values = rng.uniform(-3, 3, (7, 67)).astype('f2')[:, ::-1]
        x = input_tensor('x', values.shape, 'f16').cast('f32')
        y = (x * .5).tanh()
        kernel = Kernel('tanh_composition', y + y.sum(1, keepdims=True, order='reassociated'))
        expected_y = np.tanh(values.astype('f8') * .5)
        expected = expected_y + expected_y.sum(1, keepdims=True)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                for threads in (1, 2):
                    exe = self.compiler.build(kernel, backend=backend, target=self.target, pool=pool if threads == 2 else None,
                        schedule=Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1), threads=threads))
                    np.testing.assert_allclose(exe(x=values)[0], expected, rtol=2e-6, atol=3e-6)


if __name__ == '__main__': unittest.main()
