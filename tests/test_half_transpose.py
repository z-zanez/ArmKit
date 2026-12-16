import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, bfloat16_dtype, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.sme_integer import SMEFloat16Lowerer


def kernel_for(m, n, k, dtype):
    return Kernel('half_word_transpose_' + dtype,
                  input_tensor('a', (m, k), dtype) @ input_tensor('b', (k, n), dtype))


def schedule_for(dtype, lanes=16):
    return Schedule(matrix_engine='sme', tile=(lanes, lanes * 4, 32),
                    **({'bf16_mode': 'sme-standard'} if dtype == 'bf16' else {}))


class HalfTransposeLoweringTests(unittest.TestCase):
    def test_word_shuffle_preserves_all_bytes(self):
        target = Target('aarch64-linux-gnu', features=('sme', 'sve', 'sve2', 'sme-f16f32'), sme_bits=512)
        lowerer = SMEFloat16Lowerer(kernel_for(4, 8, 8, 'f16'), schedule_for('f16'), target)
        instructions = lowerer.pack_half_transpose(lowerer.dot.args[0], 0, 0, 0, 4, 0, 4)
        while len(instructions) == 1 and instructions[0].op == 'for': instructions = instructions[0].body
        values, stores, loads = {}, [], 0
        for ins in instructions:
            if ins.op == 'pack_load16bytes':
                values[ins.result.name] = np.arange(loads * 16, loads * 16 + 16, dtype='u1')
                loads += 1
            elif ins.op == 'shuffle16bytes':
                values[ins.result.name] = np.concatenate([values[v.name] for v in ins.args])[list(ins.attrs['mask'])]
            elif ins.op == 'pack_store16bytes': stores.append(values[ins.args[1].name])
        self.assertEqual(loads, 4)
        np.testing.assert_array_equal(np.asarray(stores), np.arange(64, dtype='u1').reshape(4, 4, 4).transpose(1, 0, 2).reshape(4, 16))

    def test_both_types_emit_transpose_and_keep_small_fallback(self):
        for dtype, feature in (('f16', 'sme-f16f32'), ('bf16', 'sme-b16f32')):
            for bits in (128, 256, 512, 1024, 2048):
                target = Target('aarch64-linux-gnu', features=('sme', 'sve', 'sve2', feature), sme_bits=bits)
                program = lower_sme(kernel_for(17, 33, 33, dtype), schedule_for(dtype, bits // 32), target)
                self.assertIn('vld1q_s8', ArmCEmitter().emit(program))
                self.assertIn('shufflevector <16 x i8>', ArmLLVMEmitter().emit(program))
            tiny = lower_sme(kernel_for(3, 3, 7, dtype), schedule_for(dtype, bits // 32), target)
            self.assertNotIn('vld1q_s8', ArmCEmitter().emit(tiny))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME with BF16 dtype provider')
class HalfTransposeNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'half-transpose'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.lanes = Target.host().sme_bits // 32

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check(self, a, b, dtype, numerical=True):
        m, k = a.shape
        n, groups = b.shape[1], (k + 1) // 2
        for backend in ('llvm', 'c'):
            exe = self.compiler.build(kernel_for(m, n, k, dtype), backend=backend, schedule=schedule_for(dtype, self.lanes))
            a_bytes = ((m + self.lanes - 1) // self.lanes) * groups * self.lanes * 4
            b_base = ((a_bytes + 63) // 64) * 64
            expected = np.full(exe.workspace_bytes, 165, 'u1')
            for operand, base in ((a, 0), (b.T, b_base)):
                extent = operand.shape[0]
                panels = (extent + self.lanes - 1) // self.lanes
                packed = np.ndarray((panels, groups, self.lanes, 2), 'u2', buffer=expected, offset=base)
                packed.fill(0)
                bits = operand.view('u2')
                for outer in range(extent):
                    for q in range(k): packed[outer // self.lanes, q // 2, outer % self.lanes, q % 2] = bits[outer, q]
            original_a, original_b = a.view('u2').copy(), b.view('u2').copy()
            owner = np.full(exe.workspace_bytes + 128, 165, 'u1')
            output = np.full(m * n + 32, 12345, 'f4')
            exe(a=a, b=b, workspace=owner[64:-64], outputs=(output[16:-16].reshape(m, n),))
            np.testing.assert_array_equal(owner[64:-64], expected)
            np.testing.assert_array_equal(owner[:64], 165)
            np.testing.assert_array_equal(owner[-64:], 165)
            np.testing.assert_array_equal(output[:16], 12345)
            np.testing.assert_array_equal(output[-16:], 12345)
            np.testing.assert_array_equal(a.view('u2'), original_a)
            np.testing.assert_array_equal(b.view('u2'), original_b)
            if numerical:
                np.testing.assert_array_equal(output[16:-16].reshape(m, n), (a.astype('f8') @ b.astype('f8')).astype('f4'))

    def test_exact_products_layouts_and_tails(self):
        rng = np.random.default_rng(92654)
        for dtype, storage in (('f16', np.float16), ('bf16', bfloat16_dtype())):
            for m, n, k in ((4, 8, 8), (5, 9, 10), (15, 17, 17), (17, 33, 33), (32, 32, 32)):
                a = (rng.integers(-16, 17, (m, k)) / 16).astype(storage)
                b = (rng.integers(-16, 17, (k, n)) / 16).astype(storage)
                for left, right in ((a, b), (a.T.copy().T, b.T.copy().T), (a[::-1], b),
                                    (a[:, ::-1], b[::-1]), (np.broadcast_to(a[:1], a.shape), b)):
                    self.check(left, right, dtype)

    def test_raw_encodings_preserved_in_packing(self):
        rng = np.random.default_rng(92655)
        for dtype, storage in (('f16', np.float16), ('bf16', bfloat16_dtype())):
            a = rng.integers(0, 65536, (17, 33), dtype='u2').view(storage)
            b = rng.integers(0, 65536, (33, 33), dtype='u2').view(storage)
            self.check(a, b, dtype, numerical=False)
            self.check(a.T.copy().T, b.T.copy().T, dtype, numerical=False)

    def test_protected_boundary(self):
        if os.environ.get('AKS_HALF_TRANSPOSE_CHILD') != '1':
            result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(Path(__file__).parent),
                '-p', 'test_half_transpose.py', '-k', 'test_protected_boundary', '-v'], capture_output=True, text=True,
                env=dict(os.environ, AKS_HALF_TRANSPOSE_CHILD='1'), timeout=180)
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / 'protected.log').write_text(result.stdout + result.stderr)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn('skipped', result.stderr)
            return
        import ctypes
        import mmap
        libc = ctypes.CDLL(None)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        for dtype, storage in (('f16', np.float16), ('bf16', bfloat16_dtype())):
            regions, arrays = [], []
            try:
                for shape in ((5, 9), (9, 9)):
                    page = mmap.PAGESIZE
                    region = mmap.mmap(-1, 2 * page)
                    regions.append(region)
                    base = np.ndarray((2 * page,), 'u1', buffer=region)
                    value = np.ndarray(shape, storage, buffer=region, offset=page - int(np.prod(shape)) * 2)
                    value.fill(1)
                    arrays.append(value)
                    self.assertEqual(libc.mprotect(base.ctypes.data + page, page, 0), 0)
                self.check(*arrays, dtype)
            finally:
                arrays.clear()
                for region in regions: region.close()


if __name__ == '__main__': unittest.main()
