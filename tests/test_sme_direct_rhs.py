from dataclasses import replace
import importlib.util
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from tests.test_packed_traversal import make_kernel, schedule_for, target


class DirectRHSTests(unittest.TestCase):
    def test_contract(self):
        from aks import packed_gemm_candidates, schedule_candidates
        self.assertNotIn('direct_rhs', Schedule().to_dict())
        s = replace(schedule_for('bf16'), direct_rhs=True, threads=2)
        self.assertEqual(s, Schedule(**s.to_dict()))
        self.assertTrue(s.child_schedule().direct_rhs)
        base = packed_gemm_candidates(target(), 'bf16', bf16_mode='sme-standard', za_tiles=(4,))
        options = schedule_candidates(base, axes={'direct_rhs': (False, True)})
        self.assertEqual([c.schedule.direct_rhs for c in options], [False, True])
        self.assertEqual([c.schedule.bf16_mode for c in options], ['sme-standard', 'sme-standard'])
        for args in (dict(direct_rhs=1), dict(direct_rhs=True),
                     dict(matrix_engine='sme', direct_rhs=True, pack_rhs=True),
                     dict(matrix_engine='sme', direct_rhs=True, cache_block=(32, 64, 32))):
            with self.assertRaises(ValueError): Schedule(**args)
        for dtype in ('i8', 'f32'):
            with self.assertRaisesRegex(NotImplementedError, 'raw FP16 or BF16'):
                lower_sme(make_kernel(17, 65, 35, dtype),
                          replace(schedule_for(dtype), direct_rhs=True), target())

    def test_workspace_emitters_and_preparations(self):
        from aks.execution_profile import _streamed_preparation
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for dtype in ('f16', 'bf16'):
                for shape in ((33, 129, 35), (17, 65, 0), (0, 65, 35), (17, 0, 35)):
                    for panel in (0, lanes * 4):
                        k = make_kernel(*shape, dtype)
                        s = replace(schedule_for(dtype, 4, lanes), direct_rhs=True, panel_columns=panel,
                                    workspace_reuse=True, output_layout='strided')
                        p = lower_sme(k, s, target(bits))
                        validate_preparations(p)
                        m, n, reduction = shape
                        expected = ((m + lanes - 1) // lanes) * ((reduction + 1) // 2) * lanes * 4
                        self.assertEqual(p.workspace_bytes, (expected + 63) // 64 * 64 if m and n else 0)
                        self.assertTrue(all(dict(r.layout).get('axis') != 1 for r in p.preparations))
                        self.assertEqual(_streamed_preparation(k, s, target(bits)), {})
                        for emitter in (ArmCEmitter, ArmLLVMEmitter):
                            source = emitter().emit(p)
                            self.assertNotIn('cblas', source)
                            if all(shape):
                                self.assertIn('zip1', source)
                                self.assertIn('zip2', source)

    def test_shared_a_only_preparation_and_work(self):
        from aks.shared_launch import lower_shared
        from aks.preparation_lowering import emit_preparation_stage
        from aks.work_profile import _compute_work
        for dtype in ('f16', 'bf16'):
            k = make_kernel(49, 129, 65, dtype)
            s = replace(schedule_for(dtype), direct_rhs=True, panel_columns=64,
                        threads=2, shared_packing=True, task_shape=(32, 96), tile=(32, 32, 32))
            stages = lower_shared(k, s, target())
            self.assertTrue(stages.producers)
            for stage in stages.producers + stages.consumers:
                for backend in ('llvm', 'c'): emit_preparation_stage(stage, backend)
            work = _compute_work(k, s.child_schedule(), target())
            old = _compute_work(k, replace(s.child_schedule(), direct_rhs=False), target())
            self.assertEqual(work, old)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME and BF16 dtype provider')
class NativeDirectRHSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_packed_layout import PackedLayoutNativeTests
        PackedLayoutNativeTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_types_tails_strides_epilogues_and_guards(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        for dtype in ('f16', 'bf16'):
            for shape in ((1, 1, 1), (33, 129, 35), (32, 128, 64), (17, 65, 0), (0, 5, 3), (5, 0, 3)):
                values = PackedTraversalNativeTests.inputs(self, shape, dtype, False, True)
                kernel = make_kernel(*shape, dtype, epilogue=True)
                for backend in ('llvm', 'c'):
                    for panel in (0, self.lanes * 4):
                        s = replace(schedule_for(dtype, 4, self.lanes), direct_rhs=True, panel_columns=panel,
                                    tile=(self.lanes * 2, self.lanes * 2, 32),
                                    workspace_reuse=True, output_layout='strided')
                        exe = self.compiler.build(kernel, backend=backend, schedule=s)
                        for strided in (False, True):
                            inputs = {n: v.T.copy().T[:, ::-1] if strided and v.ndim == 2 else v for n, v in values.items()}
                            expected = kernel.interpret(**inputs)[0]
                            before = {n: v.copy() for n, v in inputs.items()}
                            backing = np.full((shape[0] * 2 + 2, shape[1] * 2 + 2), 12345, 'f4')
                            out = backing[1:-1:2, 1:-1:2][:, ::-1]
                            work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                            exe(**inputs, outputs=(out,), workspace=work[64:-64])
                            np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
                            np.testing.assert_array_equal(backing[::2], 12345)
                            np.testing.assert_array_equal(backing[:, ::2], 12345)
                            np.testing.assert_array_equal(work[:64], 165)
                            np.testing.assert_array_equal(work[-64:], 165)
                            for n in inputs: np.testing.assert_array_equal(inputs[n], before[n])

    def test_bfloat_encodings_views_and_fpcr(self):
        import ctypes
        from aks import bfloat16_dtype
        from tests.test_bfloat16_sme import reference
        rng = np.random.default_rng(73104)
        a = rng.integers(0, 65536, (17, 35), dtype='u2').view(bfloat16_dtype())
        b = rng.integers(0, 65536, (67, 35), dtype='u2').view(bfloat16_dtype())
        ai, bi = input_tensor('a', a.shape, 'bf16'), input_tensor('b', b.shape, 'bf16')
        kernel = Kernel('direct_rhs_view', ai @ bi[1:67:2, :].T)
        ctl = ctypes.CDLL(os.environ['AKS_BFLOAT_SME_CONTROL'])
        ctl.aks_read_fpcr.restype = ctypes.c_uint64
        ctl.aks_write_fpcr.argtypes = [ctypes.c_uint64]
        ctl.aks_write_fpcr.restype = ctypes.c_uint64
        expected = reference(a, b[1:67:2, :].T)
        for backend in ('llvm', 'c'):
            for grid in ((1, 1), (1, 3), (2, 2), (4, 1)):
                s = replace(schedule_for('bf16', 4, self.lanes), direct_rhs=True,
                            tile=(grid[0] * self.lanes, grid[1] * self.lanes, 32),
                            reduction_unroll=2, load_ahead=1, packed_layout='tile-interleaved')
                exe = self.compiler.build(kernel, backend=backend, schedule=s)
                saved = ctl.aks_read_fpcr()
                try:
                    setting = ctl.aks_write_fpcr(saved | 8194)
                    result = exe(a=a, b=b)[0]
                    self.assertEqual(ctl.aks_read_fpcr(), setting)
                    np.testing.assert_array_equal(result.view('u4'), expected.view('u4'))
                finally: ctl.aks_write_fpcr(saved)

    def test_shared_preparation_and_compiler_free_aot(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        shape = (49, 129, 65)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            for dtype in ('f16', 'bf16'):
                values = PackedTraversalNativeTests.inputs(self, shape, dtype)
                kernel = make_kernel(*shape, dtype)
                s = replace(schedule_for(dtype, 4, self.lanes), direct_rhs=True,
                            threads=2, shared_packing=True, task_shape=(32, 96),
                            tile=(self.lanes * 2, self.lanes * 2, 32), panel_columns=self.lanes * 4)
                for backend in ('llvm', 'c'):
                    exe = self.compiler.build(kernel, backend=backend, schedule=s, pool=pool)
                    path = self.root / ('direct-rhs-aot-' + dtype + '-' + backend)
                    export_bundle(exe, path)
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                        loaded = OperatorBundle(path).load(pool=pool)
                        self.assertTrue(loaded.schedule.direct_rhs)
                        call = loaded.prepare_launch(**values)
                        for value in (1, -2):
                            values['a'].fill(value)
                            values['b'].fill(value + 3)
                            np.testing.assert_array_equal(call()[0], kernel.interpret(**values)[0])


if __name__ == '__main__': unittest.main()
