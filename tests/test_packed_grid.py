from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from tests.test_packed_traversal import make_kernel, schedule_for, target
from tests.test_packed_unroll import canonical_setup, matrix_trace


def instructions(body):
    for ins in body:
        yield ins
        yield from instructions(ins.body)


class PackedGridTests(unittest.TestCase):
    def test_grid_work_counts_and_tuning(self):
        from aks import packed_gemm_candidates, schedule_candidates
        from aks.work_profile import _compute_work
        kernel = make_kernel(33, 17, 35, 'bf16')
        base = packed_gemm_candidates(target(), 'bf16', bf16_mode='sme-standard', za_tiles=(4,))
        configs = schedule_candidates(base, axes={'tile': ((16, 64, 32), (32, 32, 32), (64, 16, 32))})
        self.assertEqual(len(configs), 3)
        for config in configs:
            schedule = config.schedule
            bm, bn, _ = schedule.tile
            work = _compute_work(kernel, schedule, target())
            blocks = ((33 + bm - 1) // bm) * ((17 + bn - 1) // bn)
            self.assertEqual(work['za_zeroes'], blocks)
            self.assertEqual(work['za_row_exports'], 66)
            expected = 3 * 2 * 18 if bm == 16 else blocks * 4 * 18
            self.assertEqual(work['sme_outer_products'], expected)

    def test_shared_loads_and_workspace(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for dtype in ('i8', 'f16', 'bf16'):
                kernel = make_kernel(lanes * 4 + 1, lanes * 4 + 1, 35, dtype, epilogue=True)
                original = lower_sme(kernel, schedule_for(dtype, 4, lanes), target(bits))
                for mr, nr in ((2, 1), (2, 2), (3, 1), (4, 1)):
                    schedule = replace(schedule_for(dtype, 4, lanes), tile=(mr * lanes, nr * lanes, 32))
                    candidate = lower_sme(kernel, schedule, target(bits))
                    self.assertEqual(candidate.workspace_bytes, original.workspace_bytes)
                    self.assertEqual(canonical_setup(candidate.setup), canonical_setup(original.setup))
                    body = list(instructions(candidate.body))
                    self.assertEqual(sum(i.op == 'arm_mopa_' + dtype for i in body), mr * nr)
                    self.assertEqual(sum(i.op in ('arm_load_i8', 'arm_load_f16', 'arm_load_bf16') for i in body), mr + nr)
                    for emitter in (ArmCEmitter, ArmLLVMEmitter):
                        self.assertNotIn('cblas', emitter().emit(candidate))

    def test_unroll_order_and_empty(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for shape in ((1, 1, 1), (33, 65, 35), (5, 7, 0), (0, 5, 7), (5, 0, 7)):
                kernel = make_kernel(*shape, dtype)
                for grid in ((32, 32, 32), (64, 16, 32)):
                    for order in ('row-major', 'column-major'):
                        schedule = replace(schedule_for(dtype), tile=grid, tile_order=order)
                        reference = lower_sme(kernel, schedule, target())
                        for factor in (2, 4, 8):
                            candidate = lower_sme(kernel, replace(schedule, reduction_unroll=factor), target())
                            self.assertEqual(matrix_trace(candidate), matrix_trace(reference))
                        if 0 in shape[:2]: self.assertEqual(reference.workspace_bytes, 0)

    def test_illegal_and_grouped(self):
        for tile in ((17, 32, 32), (32, 48, 32), (80, 16, 32)):
            with self.assertRaises(ValueError):
                lower_sme(make_kernel(33, 65, 35, 'i8'), replace(schedule_for('i8'), tile=tile), target())
        with self.assertRaisesRegex(NotImplementedError, 'raw INT8'):
            lower_sme(make_kernel(33, 65, 35, 'i8', grouped=True),
                      replace(schedule_for('i8'), tile=(32, 32, 32)), target())


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME and BF16 provider')
class PackedGridNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks import Target
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'packed-grid')
        cls.lanes = Target.host().sme_bits // 32

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check(self, shape, dtype, raw=False, strided=False, epilogue=False, unroll=1, load_ahead=0,
              grids=((2, 1), (2, 2), (3, 1), (4, 1))):
        from aks import bfloat16_dtype
        from tests.test_bfloat16_sme import reference
        m, n, k = shape
        rng = np.random.default_rng(9317)
        storage = dict(i8=np.int8, f16=np.float16, bf16=bfloat16_dtype())[dtype]
        values = {name: rng.integers(-4, 5, dims).astype(storage)
                  for name, dims in (('a', (m, k)), ('b', (k, n)))}
        if raw:
            values = {name: rng.integers(0, 65536, v.shape, dtype='u2').view(storage) for name, v in values.items()}
        if strided: values = {name: v.T.copy().T[:, ::-1] for name, v in values.items()}
        if epilogue: values['bias'] = rng.integers(-2, 3, n).astype('f4')
        kernel = make_kernel(*shape, dtype, epilogue=epilogue)
        expected = reference(values['a'], values['b']) if raw else kernel.interpret(**values)[0]
        inputs = {name: v.tobytes() for name, v in values.items()}
        for backend in ('llvm', 'c'):
            for order in ('row-major', 'column-major'):
                for mr, nr in grids:
                    schedule = replace(schedule_for(dtype, 4, self.lanes), tile=(mr * self.lanes, nr * self.lanes, 32),
                                       tile_order=order, reduction_unroll=unroll, load_ahead=load_ahead)
                    exe = self.compiler.build(kernel, backend=backend, schedule=schedule)
                    work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                    owner = np.full(m * n + 32, 12345, 'i4' if dtype == 'i8' and not epilogue else 'f4')
                    out = owner[16:-16].reshape(m, n)
                    exe(**values, outputs=(out,), workspace=work[64:-64])
                    np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
                    np.testing.assert_array_equal(work[:64], 165)
                    np.testing.assert_array_equal(work[-64:], 165)
                    np.testing.assert_array_equal(owner[:16], 12345)
                    np.testing.assert_array_equal(owner[-16:], 12345)
                    self.assertEqual({name: v.tobytes() for name, v in values.items()}, inputs)

    def test_types_tails_and_epilogues(self):
        for dtype in ('i8', 'f16', 'bf16'):
            self.check((self.lanes * 4 + 1, self.lanes * 2 + 1, 35), dtype, strided=True, epilogue=True)
            self.check((self.lanes * 2, self.lanes * 2, 32), dtype, unroll=2)

    def test_empty_and_tiny(self):
        for shape in ((0, 9, 3), (9, 0, 3), (5, 7, 0), (1, 1, 1)):
            self.check(shape, 'i8')

    def test_bfloat_special_values(self):
        self.check((17, 19, 35), 'bf16', raw=True, unroll=4)


if __name__ == '__main__': unittest.main()
