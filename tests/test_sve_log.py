import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_math import LOG_COEFFICIENTS
from test_sve_exp import instructions


def log_reference(values):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log(values.astype('f8')).astype('f4')


def ordered_bits(values):
    bits = np.asarray(values, 'f4').view('u4').astype('i8')
    return np.where(bits & 0x80000000, 0x80000000 - (bits & 0x7fffffff), 0x80000000 + bits)


def check_log(actual, values, max_ulp=4):
    reference = log_reference(values)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(reference))
    np.testing.assert_array_equal(np.isinf(actual), np.isinf(reference))
    valid = ~np.isnan(reference)
    np.testing.assert_array_equal(np.signbit(actual[valid]), np.signbit(reference[valid]))
    finite = np.isfinite(reference)
    distance = np.abs(ordered_bits(actual[finite]) - ordered_bits(reference[finite]))
    error = int(distance.max(initial=0))
    if error > max_ulp:
        raise AssertionError(f'log error {error} ULP for input {values[finite][distance.argmax()]}')
    np.testing.assert_array_equal(actual[values == 1].view('u4'), 0)
    return error


def accuracy_inputs():
    rng = np.random.default_rng(527110)
    positive = rng.integers(1, 0x7f800000, 1_000_003, dtype='u4')
    subnormal = rng.integers(1, 0x00800000, 100_003, dtype='u4')
    boundaries = np.concatenate([
        np.ldexp(np.ones(254, 'f8'), np.arange(-126, 128)).astype('f4'),
        np.ldexp(np.full(254, 2 / 3, 'f8'), np.arange(-125, 129)).astype('f4')]).view('u4')
    adjacent = np.concatenate([boundaries + offset if offset >= 0 else boundaries - (-offset)
                               for offset in range(-8, 9)])
    near_one = np.arange(0x3f800000 - 65536, 0x3f800000 + 65537, dtype='u4')
    edges = np.array([0, 0x80000000, 1, 2, 0x007fffff, 0x00800000, 0x00800001,
                      0x3f800000, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc12345,
                      0x7f812345, 0xffc12345, 0xff812345, 0xbf800000], 'u4')
    signed = rng.integers(0, 2**32, 100_003, dtype='u4')
    return np.concatenate([positive, subnormal, adjacent, near_one, signed, edges]).view('f4')


class SVELogTests(unittest.TestCase):
    def test_internal_nan_literal(self):
        from aks.codegen import CEmitter
        self.assertEqual(CEmitter().literal(float('nan')), 'NAN')
        self.assertEqual(CEmitter().literal(float('inf')), 'INFINITY')
        self.assertEqual(CEmitter().literal(-float('inf')), '-INFINITY')

    def test_shared_lowering_and_optional_license(self):
        for bits in (128, 256, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = Schedule(matrix_engine='sve', tile=(1, bits // 32, 1))
            for shape in ((), (0,), (17,), (3, 35)):
                x = input_tensor('x', shape)
                p = lower_sve(Kernel('log_expression', x.log()), schedule, target)
                if np.prod(shape, dtype=int) == 0:
                    self.assertEqual(p.body, [])
                    continue
                ops = list(instructions(p.body))
                self.assertTrue(any(i.op == 'arm_shift_right_i32' for i in ops))
                self.assertTrue(any(i.op == 'arm_integer_uge' for i in ops))
                self.assertFalse(any(i.op in ('log', 'arm_extract') for i in ops))
                for emitter in (VectorCEmitter, VectorLLVMEmitter):
                    code = emitter().emit(p)
                    self.assertNotIn('logf(', code)
                    self.assertNotIn('vsln(', code)
                    self.assertNotIn('smstart', code)
                    self.assertIn('Copyright (c) 2019-2026, Arm Limited.', code)
                    if emitter is VectorCEmitter:
                        self.assertIn('= NAN;', code)
                        self.assertNotIn('= nan;', code)
            p = lower_sve(Kernel('no_log', input_tensor('x', (17,)) + 1), schedule, target)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertNotIn('sve/logf.c', emitter().emit(p))

    def test_composition_and_rejections(self):
        target = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-f32f32'), sve_bits=512, sme_bits=512)
        s = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        x = input_tensor('x', (3, 35))
        z = x - x.max(1, keepdims=True)
        p = lower_sve(Kernel('log_softmax', z - z.exp().sum(1, keepdims=True, order='reassociated').log()), s, target)
        for emitter in (VectorCEmitter, VectorLLVMEmitter): emitter().emit(p)
        for dtype in ('f16', 'bf16'):
            with self.assertRaisesRegex(NotImplementedError, 'explicit FP32'):
                lower_sve(Kernel('half_log', input_tensor('x', (17,), dtype).log()), s, target)
        with self.assertRaises(NotImplementedError):
            lower_sve(Kernel('fast_log', x.log()), Schedule(matrix_engine='sve', tile=(1, 16, 1), math_mode='fast'), target)
        from aks.arm import lower_sme
        a, b = input_tensor('a', (16, 32)), input_tensor('b', (32, 32))
        with self.assertRaises(NotImplementedError):
            lower_sme(Kernel('streaming_log', (a @ b).log()), Schedule(matrix_engine='sme'), target)

    def test_range_reduction_candidate_accuracy(self):
        x = accuracy_inputs()
        x = x[(x > 0) & np.isfinite(x)]
        def fma(a, b, c):
            return (np.asarray(a, 'f4').astype('f8') + np.asarray(b, 'f4').astype('f8') *
                    np.asarray(c, 'f4').astype('f8')).astype('f4')
        encoding = x.view('u4') - np.uint32(0x3f2aaaab)
        small = x < np.float32(2**-126)
        encoding[small] = ((x[small] * np.float32(2**23)).view('u4') - np.uint32(0x3f2aaaab) - np.uint32(23 << 23))
        n = (encoding.view('i4') >> 23).astype('f4')
        r = ((encoding & 0x007fffff) + np.uint32(0x3f2aaaab)).view('f4') - np.float32(1)
        r2 = r * r
        c = LOG_COEFFICIENTS
        p, q, y = fma(c[2], r, c[1]), fma(c[4], r, c[3]), fma(c[6], r, c[5])
        p = fma(p, r2, c[0])
        q = fma(q, r2, p)
        y = fma(y, r2, q)
        p = fma(r, n, float.fromhex('0x1.62e43p-1'))
        self.assertLessEqual(check_log(fma(p, r2, y), x), 4)

    def test_signed_ulp_metric(self):
        self.assertEqual(int(ordered_bits(np.array([-0.], 'f4'))[0]), int(ordered_bits(np.array([0.], 'f4'))[0]))
        x = np.array([-2., -1., 0., 1., 2.], 'f4')
        self.assertTrue(np.all(np.diff(ordered_bits(x)) > 0))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated SVE machine')
class NativeSVELogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'sve-log'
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
        kernel = Kernel('sve_log_accuracy', input_tensor('x', values.shape).log())
        for backend in ('llvm', 'c'):
            exe = self.build(kernel, backend)
            max_error = check_log(exe(x=values)[0], values)
            print('SVE_LOG_ACCURACY', backend, len(values), max_error, flush=True)
            path = self.root / ('aot-' + backend)
            export_bundle(exe, path)
            self.assertIn('MIT License', (path / 'licenses/sve-log.LICENSE').read_text())
            with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                check_log(OperatorBundle(path).load()(x=values)[0], values)

    def test_tails_strides_guards_and_changed_inputs(self):
        for shape in ((), (0,), (1,), (self.lanes - 1,), (self.lanes + 1,), (3, 35)):
            size = int(np.prod(shape))
            values = np.linspace(.01, 10, max(1, size * 2), dtype='f4')[:size * 2:2][::-1].reshape(shape)
            kernel = Kernel('log_layout', input_tensor('x', shape).log())
            for backend in ('llvm', 'c'):
                for mode in ('masked', 'split-full'):
                    exe = self.build(kernel, backend, vector_loop=mode)
                    output = np.full(size + 32, 12345, 'f4')
                    work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                    for scale in (1, 2):
                        values[...] *= scale
                        before = values.copy()
                        actual = exe(x=values, outputs=(output[16:-16].reshape(shape),), workspace=work[64:-64])[0]
                        check_log(actual, values)
                        np.testing.assert_array_equal(values, before)
                        np.testing.assert_array_equal(output[:16], 12345)
                        np.testing.assert_array_equal(output[-16:], 12345)
                        np.testing.assert_array_equal(work[:64], 165)
                        np.testing.assert_array_equal(work[-64:], 165)

    def test_log_softmax_half_storage_and_parallel(self):
        x = input_tensor('x', (5, 67))
        z = x - x.max(1, keepdims=True)
        kernel = Kernel('stable_log_softmax', z - z.exp().sum(1, keepdims=True, order='reassociated').log())
        values = np.linspace(-90, 90, 335, dtype='f4').reshape(5, 67)[:, ::-1]
        expected = values.astype('f8') - values.max(1, keepdims=True)
        expected -= np.log(np.exp(expected).sum(1, keepdims=True))
        for backend in ('llvm', 'c'):
            np.testing.assert_allclose(self.build(kernel, backend)(x=values)[0], expected, rtol=2e-6, atol=1e-6)
        from aks import CpuTopology
        from aks.pool import NativePool
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            half = input_tensor('x', (7, 35), 'f16')
            half_kernel = Kernel('half_storage_log', half.cast('f32').log().cast('f16'))
            values = np.linspace(.1, 10, 245, dtype='f2').reshape(7, 35)
            for backend in ('llvm', 'c'):
                exe = self.compiler.build(half_kernel, backend=backend, target=self.target, pool=pool,
                    schedule=Schedule(matrix_engine='sve', tile=(1, self.lanes, 1), threads=2, task_rows=2))
                np.testing.assert_allclose(exe(x=values)[0], log_reference(values).astype('f2'), rtol=1e-3, atol=0)

    def test_protected_tail_reads(self):
        import ctypes
        import mmap
        page = mmap.PAGESIZE
        for backend in ('llvm', 'c'):
            for n in (1, self.lanes - 1, self.lanes + 1):
                exe = self.build(Kernel('log_guard', input_tensor('x', (n,)).log()), backend)
                child = os.fork()
                if child == 0:
                    try:
                        mapping = mmap.mmap(-1, 2 * page)
                        raw = np.frombuffer(mapping, 'u1')
                        values = raw[page - n * 4:page].view('f4')
                        values[:] = np.linspace(.1, 2, n)
                        values[-1] = np.array([1], 'u4').view('f4')[0]
                        libc = ctypes.CDLL(None)
                        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                        if libc.mprotect(raw.ctypes.data + page, page, 0): os._exit(2)
                        check_log(exe(x=values)[0], values)
                        os._exit(0)
                    except BaseException:
                        os._exit(3)
                _, status = os.waitpid(child, 0)
                self.assertEqual(status, 0, (backend, n, status))


if __name__ == '__main__': unittest.main()
