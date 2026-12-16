import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_math import EXP2_FRACTION_BITS


def instructions(block):
    for ins in block:
        yield ins
        yield from instructions(ins.body)


def exp_reference(values):
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        return np.exp(values.astype('f8')).astype('f4')


def check_exp(actual, values, max_ulp=4):
    reference = exp_reference(values)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(reference))
    np.testing.assert_array_equal(np.isinf(actual), np.isinf(reference))
    finite = np.isfinite(reference)
    np.testing.assert_array_equal(np.signbit(actual[~np.isnan(reference)]), False)
    distance = np.abs(actual[finite].view('u4').astype('i8') - reference[finite].view('u4').astype('i8'))
    error = int(distance.max(initial=0))
    if error > max_ulp:
        index = int(distance.argmax())
        raise AssertionError(f'exp error {error} ULP for input {values[finite][index]}')
    return error


def accuracy_inputs():
    rng = np.random.default_rng(475901)
    points = ((np.arange(-125, 126, dtype='f8') + .5) * np.log(2)).astype('f4')
    boundaries = [points]
    low, high = points, points
    for _ in range(4):
        low = np.nextafter(low, np.float32(-np.inf))
        high = np.nextafter(high, np.float32(np.inf))
        boundaries += [low, high]
    special = np.array([0, -0., -87, 87, -103, -104, 88, 89, 1000, -1000,
                        np.inf, -np.inf, np.nan], 'f4')
    return np.concatenate([rng.uniform(-104, 89, 1_000_003).astype('f4'),
        rng.integers(0, 2**32, 100_003, dtype='u4').view('f4'), *boundaries, special])


class SVEExpTests(unittest.TestCase):
    def test_shared_all_vector_lowering(self):
        for bits in (128, 256, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for shape in ((), (0,), (17,), (3, 35), (2, 3, 5)):
                x = input_tensor('x', shape)
                s = Schedule(matrix_engine='sve', tile=(1, bits // 32, 1))
                p = lower_sve(Kernel('exp_expression', x.exp()), s, target)
                ops = list(instructions(p.body))
                if np.prod(shape, dtype=int) == 0:
                    self.assertEqual(p.body, [])
                    continue
                self.assertTrue(any(i.op == 'arm_scale' for i in ops))
                self.assertFalse(any(i.op in ('exp', 'arm_extract') for i in ops))
                self.assertTrue(any(i.op == 'arm_fma' for i in ops))
                self.assertTrue(any(i.op == 'arm_fexpa' for i in ops))
                for emitter in (VectorCEmitter, VectorLLVMEmitter):
                    code = emitter().emit(p)
                    self.assertNotIn('expf(', code)
                    self.assertNotIn('vsExp', code)
                    self.assertNotIn('smstart', code)
                    self.assertNotIn('aks_exp2_table', code)
                    self.assertIn('svexpa_f32' if emitter is VectorCEmitter else 'llvm.aarch64.sve.fexpa.x', code)
                    self.assertIn('Copyright (c) 2019-2026, Arm Limited.', code)

    def test_fexpa_coefficient_bits_and_optional_emission(self):
        from decimal import Decimal, localcontext
        import struct
        with localcontext() as ctx:
            ctx.prec = 80
            expected = tuple(struct.unpack('<I', struct.pack('<f', float(Decimal(2) ** (Decimal(j) / 64))))[0]
                             for j in range(64))
        self.assertEqual(EXP2_FRACTION_BITS, expected)
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        p = lower_sve(Kernel('no_exp', input_tensor('x', (17,)) + 1),
                      Schedule(matrix_engine='sve', tile=(1, 16, 1)), target)
        for emitter in (VectorCEmitter, VectorLLVMEmitter):
            self.assertNotIn('aks_exp2_table', emitter().emit(p))
            self.assertNotIn('expa', emitter().emit(p))

    def test_composition_and_rejections(self):
        target = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-f32f32'), sve_bits=512, sme_bits=512)
        s = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        x = input_tensor('x', (3, 35))
        e = (x - x.max(1, keepdims=True)).exp()
        p = lower_sve(Kernel('softmax', e / e.sum(1, keepdims=True, order='reassociated')), s, target)
        for emitter in (VectorCEmitter, VectorLLVMEmitter): emitter().emit(p)
        for dtype in ('f16', 'bf16'):
            with self.assertRaisesRegex(NotImplementedError, 'explicit FP32'):
                lower_sve(Kernel('half_exp', input_tensor('x', (17,), dtype).exp()), s, target)
        with self.assertRaises(NotImplementedError):
            lower_sve(Kernel('fast_exp', x.exp()), Schedule(matrix_engine='sve', tile=(1, 16, 1), math_mode='fast'), target)
        from aks.arm import lower_sme
        a, b = input_tensor('a', (16, 32)), input_tensor('b', (32, 32))
        with self.assertRaises(NotImplementedError):
            lower_sme(Kernel('streaming_exp', (a @ b).exp()), Schedule(matrix_engine='sme'), target)

    def test_range_reduction_candidate_accuracy(self):
        x = accuracy_inputs()
        x = x[(x > -104) & (x < 89)]
        def fma(a, b, c):
            return (np.asarray(a, 'f4').astype('f8') + np.asarray(b, 'f4').astype('f8') *
                    np.asarray(c, 'f4').astype('f8')).astype('f4')
        z = fma(196735, x, 1.4426950408889634)
        n = z - np.float32(196735)
        r = fma(x, n, -0.693145751953125)
        r = fma(r, n, -1.428606765330187e-6)
        p = fma(r, r * r, fma(1/2, r, 1/6))
        offset = np.where(x > 0, np.float32(32), np.float32(-32))
        encoded = (z - offset).view('u4')
        coefficient = np.array(EXP2_FRACTION_BITS, 'u4')[encoded & 63] & 0x7fffff
        scale = (coefficient | (((encoded >> 6) & 255) << 23)).view('f4')
        with np.errstate(over='ignore', under='ignore'):
            self.assertLessEqual(check_exp(np.ldexp(fma(scale, scale, p), offset.astype('i4')), x), 4)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated SVE machine')
class NativeSVEExpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'sve-exp'
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')
        cls.target = Target.host()
        cls.lanes = cls.target.sve_bits // 32

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def build(self, kernel, backend, **options):
        return self.compiler.build(kernel, backend=backend, target=self.target,
            schedule=Schedule(matrix_engine='sve', tile=(1, self.lanes, 1), **options))

    def test_full_range_accuracy_specials_and_aot(self):
        from aks import export_bundle, OperatorBundle
        values = accuracy_inputs()
        kernel = Kernel('sve_exp_accuracy', input_tensor('x', values.shape).exp())
        for backend in ('llvm', 'c'):
            exe = self.build(kernel, backend)
            max_error = check_exp(exe(x=values)[0], values)
            print('SVE_EXP_ACCURACY', backend, len(values), max_error, flush=True)
            path = self.root / ('aot-' + backend)
            export_bundle(exe, path)
            self.assertIn('MIT License', (path / 'licenses/sve-exp.LICENSE').read_text())
            with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                loaded = OperatorBundle(path).load()
                check_exp(loaded(x=values)[0], values)

    def test_tails_strides_guards_and_changed_inputs(self):
        for shape in ((), (0,), (1,), (self.lanes - 1,), (self.lanes + 1,), (3, 35)):
            size = int(np.prod(shape))
            values = np.linspace(-5, 5, max(1, size * 2), dtype='f4')[:size * 2:2].reshape(shape)
            kernel = Kernel('exp_layout', input_tensor('x', shape).exp())
            for backend in ('llvm', 'c'):
                for mode in ('masked', 'split-full'):
                    exe = self.build(kernel, backend, vector_loop=mode)
                    output = np.full(size + 32, 12345, 'f4')
                    work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                    for shift in (0, 1):
                        values[...] += shift
                        before = values.copy()
                        actual = exe(x=values, outputs=(output[16:-16].reshape(shape),), workspace=work[64:-64])[0]
                        check_exp(actual, values)
                        np.testing.assert_array_equal(values, before)
                        np.testing.assert_array_equal(output[:16], 12345)
                        np.testing.assert_array_equal(output[-16:], 12345)
                        np.testing.assert_array_equal(work[:64], 165)
                        np.testing.assert_array_equal(work[-64:], 165)

    def test_softmax_reduction_half_storage_and_parallel(self):
        x = input_tensor('x', (5, 67))
        e = (x - x.max(1, keepdims=True)).exp()
        kernel = Kernel('stable_softmax', e / e.sum(1, keepdims=True, order='reassociated'))
        values = np.linspace(-90, 90, 5 * 67, dtype='f4').reshape(5, 67)[:, ::-1]
        expected = np.exp(values.astype('f8') - values.max(1, keepdims=True))
        expected /= expected.sum(1, keepdims=True)
        for backend in ('llvm', 'c'):
            actual = self.build(kernel, backend)(x=values)[0]
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-8)
        from aks import CpuTopology
        from aks.pool import NativePool
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            half = input_tensor('x', (7, 35), 'f16')
            half_kernel = Kernel('half_storage_exp', half.cast('f32').exp().cast('f16'))
            values = np.linspace(-4, 4, 245, dtype='f2').reshape(7, 35)
            for backend in ('llvm', 'c'):
                exe = self.compiler.build(half_kernel, backend=backend, target=self.target, pool=pool,
                    schedule=Schedule(matrix_engine='sve', tile=(1, self.lanes, 1), threads=2, task_rows=2))
                np.testing.assert_allclose(exe(x=values)[0], exp_reference(values).astype('f2'), rtol=1e-3, atol=0)

    def test_protected_tail_reads(self):
        import ctypes
        import mmap
        page = mmap.PAGESIZE
        for backend in ('llvm', 'c'):
            for n in (1, self.lanes - 1, self.lanes + 1):
                exe = self.build(Kernel('exp_guard', input_tensor('x', (n,)).exp()), backend)
                child = os.fork()
                if child == 0:
                    try:
                        mapping = mmap.mmap(-1, 2 * page)
                        raw = np.frombuffer(mapping, 'u1')
                        values = raw[page - n * 4:page].view('f4')
                        values[:] = np.linspace(-2, 2, n)
                        values[-1] = -104
                        libc = ctypes.CDLL(None)
                        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                        if libc.mprotect(raw.ctypes.data + page, page, 0): os._exit(2)
                        check_exp(exe(x=values)[0], values)
                        os._exit(0)
                    except BaseException:
                        os._exit(3)
                _, status = os.waitpid(child, 0)
                self.assertEqual(status, 0, (backend, n, status))

    def test_overflow_and_subnormal_boundaries(self):
        points = np.array([np.log(np.float64(np.finfo('f4').max)), -126 * np.log(2),
                           -149 * np.log(2), -150 * np.log(2)], 'f4')
        boundaries = [points]
        low, high = points, points
        for _ in range(2048):
            low = np.nextafter(low, np.float32(-np.inf))
            high = np.nextafter(high, np.float32(np.inf))
            boundaries += [low, high]
        values = np.concatenate(boundaries)
        kernel = Kernel('exp_boundaries', input_tensor('x', values.shape).exp())
        for backend in ('llvm', 'c'):
            check_exp(self.build(kernel, backend)(x=values)[0], values)

    def test_table_reduction_boundaries(self):
        center = ((np.arange(-9603, 8219, dtype='f8') + .5) * (np.log(2) / 64)).astype('f4')
        values = np.concatenate([np.nextafter(center, np.float32(-np.inf)), center,
                                 np.nextafter(center, np.float32(np.inf))])
        kernel = Kernel('exp_table_boundaries', input_tensor('x', values.shape).exp())
        for backend in ('llvm', 'c'):
            check_exp(self.build(kernel, backend)(x=values)[0], values)


if __name__ == '__main__': unittest.main()
