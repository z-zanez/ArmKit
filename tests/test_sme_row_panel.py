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
from aks.sme_outline import stream_regions
from tests.test_packed_traversal import make_kernel, schedule_for, target


def row_kernel(shape, dtype):
    kernel = make_kernel(*shape, dtype, epilogue=True)
    return Kernel('row_panel_epilogue', kernel.outputs[0] + input_tensor('row_bias', (shape[0], 1)))


class RowPanelTests(unittest.TestCase):
    def test_schedule_workspace_and_profile(self):
        from dataclasses import fields
        from aks.execution_profile import _streamed_preparation
        from aks.work_profile import _compute_work
        self.assertNotIn('panel_rows', Schedule().to_dict())
        names = [f.name for f in fields(Schedule)]
        self.assertEqual(names[names.index('direct_rhs'):names.index('panel_rows') + 1],
                         ['direct_rhs', 'za_pack', 'panel_rows'])
        s = replace(schedule_for('bf16'), tile=(32, 32, 32), panel_rows=128)
        self.assertEqual(s, Schedule(**s.to_dict()))
        self.assertEqual(replace(s, threads=2).child_schedule(), s)
        for options in (dict(panel_rows=1), dict(panel_rows=True), dict(panel_rows=-1),
                        dict(matrix_engine='sme', panel_rows=128, panel_columns=128),
                        dict(matrix_engine='sme', panel_rows=128, cache_block=(32, 32, 32)),
                        dict(matrix_engine='sme', panel_rows=128, outline_tiles=True)):
            with self.assertRaises(ValueError): Schedule(**options)
        kernel = make_kernel(768, 512, 256, 'bf16')
        program = lower_sme(kernel, s, target())
        self.assertEqual(program.workspace_bytes, (128 + 512) * 256 * 2)
        self.assertEqual(_compute_work(kernel, s, target()),
                         _compute_work(kernel, replace(s, panel_rows=0), target()))
        self.assertEqual(_streamed_preparation(kernel, s, target())['streamed_preparation'],
                         dict(operand='lhs', capacity_bytes=65536,
                              packed_bytes_per_call=393216, streaming_regions=6))
        with self.assertRaises(ValueError): lower_sme(kernel, replace(s, panel_rows=33), target())
        for dtype, grouped in (('f32', False), ('i8', True)):
            with self.assertRaises(NotImplementedError):
                lower_sme(make_kernel(17, 65, 35, dtype, grouped), replace(schedule_for(dtype), panel_rows=64), target())

    def test_local_bounds_and_preparation_axis(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for dtype in ('i8', 'f16', 'bf16'):
                for shape in ((lanes * 8 + 1, lanes * 4 + 1, 35), (17, 65, 0), (0, 5, 3), (17, 0, 3)):
                    for layout in ('panel-major', 'tile-interleaved'):
                        s = replace(schedule_for(dtype, 4, lanes), panel_rows=lanes * 4,
                                    packed_layout=layout, output_layout='strided', workspace_reuse=True)
                        p = lower_sme(row_kernel(shape, dtype), s, target(bits))
                        validate_preparations(p)
                        full, tail = divmod(shape[0], s.panel_rows)
                        spans = ([s.panel_rows] if full else []) + ([tail] if tail else [])
                        if not shape[1]: spans = []
                        self.assertEqual([r.body[0].attrs['value'] for r in stream_regions(p)], spans)
                        self.assertTrue(all(dict(r.layout)['axis'] == 1 for r in p.preparations
                                            if dict(r.layout).get('kind') == 'sme-words'))
                        for emitter in (ArmCEmitter, ArmLLVMEmitter):
                            self.assertNotIn('cblas', emitter().emit(p))

    def test_shared_rhs_and_private_lhs_relocation(self):
        from aks.shared_launch import lower_shared
        from aks.preparation_lowering import emit_preparation_stage
        for direct in (False, True):
            s = replace(schedule_for('bf16'), panel_rows=64, tile=(32, 32, 32),
                        threads=2, shared_packing=True, task_shape=(96, 64),
                        za_pack=True, direct_rhs=direct, workspace_reuse=True)
            stages = lower_shared(row_kernel((193, 65, 67), 'bf16'), s, target())
            word_packs = [p for p in stages.plan.to_dict()['preparations']
                          if p['identity']['layout'].get('kind') == 'sme-words']
            self.assertEqual(bool(word_packs), not direct)
            self.assertTrue(all(p['identity']['layout']['axis'] == 1 for p in word_packs))
            for stage in stages.producers + stages.consumers:
                refs = stage.program.workspace_references
                self.assertEqual(len(refs), len({r[0] for r in refs}))
                for backend in ('c', 'llvm'): emit_preparation_stage(stage, backend)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME and BF16 dtype provider')
class NativeRowPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_packed_layout import PackedLayoutNativeTests
        PackedLayoutNativeTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_types_tails_strides_and_row_epilogue(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        for dtype in ('i8', 'f16', 'bf16'):
            for shape in ((129, 65, 67), (128, 64, 64), (17, 65, 0), (1, 1, 1), (0, 5, 3)):
                values = PackedTraversalNativeTests.inputs(self, shape, dtype, False, True)
                values['row_bias'] = np.arange(shape[0], dtype='f4').reshape(-1, 1) / 8
                kernel = row_kernel(shape, dtype)
                for backend in ('llvm', 'c'):
                    for layout in ('panel-major', 'tile-interleaved'):
                        s = replace(schedule_for(dtype, 4, self.lanes), panel_rows=self.lanes * 4,
                                    tile=(self.lanes * 2, self.lanes * 2, 32), packed_layout=layout,
                                    za_pack=dtype != 'i8', output_layout='strided', workspace_reuse=True,
                                    tile_order='row-major' if layout == 'panel-major' else 'column-major')
                        exe = self.compiler.build(kernel, backend=backend, schedule=s)
                        for transposed in (False, True):
                            inputs = {n: v.T.copy().T[::-1, ::-1] if transposed and v.ndim == 2 else v
                                      for n, v in values.items()}
                            expected = kernel.interpret(**inputs)[0]
                            backing = np.full((shape[0] * 2 + 2, shape[1] * 2 + 2), 12345, 'f4')
                            out = backing[1:-1:2, 1:-1:2][::-1, ::-1]
                            work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                            exe(**inputs, outputs=(out,), workspace=work[64:-64])
                            np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
                            np.testing.assert_array_equal(backing[::2], 12345)
                            np.testing.assert_array_equal(backing[:, ::2], 12345)
                            np.testing.assert_array_equal(work[:64], 165)
                            np.testing.assert_array_equal(work[-64:], 165)

    def test_bfloat_special_values_and_fpcr(self):
        import ctypes
        from aks import bfloat16_dtype
        from tests.test_bfloat16_sme import reference
        rng = np.random.default_rng(79351)
        a = rng.integers(0, 65536, (129, 67), dtype='u2').view(bfloat16_dtype())
        b = rng.integers(0, 65536, (130, 67), dtype='u2').view(bfloat16_dtype())
        ai, bi = input_tensor('a', a.shape, 'bf16'), input_tensor('b', b.shape, 'bf16')
        kernel = Kernel('row_panel_special', ai @ bi[1:130:2, :].T)
        expected = reference(a, b[1:130:2, :].T)
        ctl = ctypes.CDLL(os.environ['AKS_BFLOAT_SME_CONTROL'])
        ctl.aks_read_fpcr.restype = ctypes.c_uint64
        ctl.aks_write_fpcr.argtypes = [ctypes.c_uint64]
        ctl.aks_write_fpcr.restype = ctypes.c_uint64
        for backend in ('llvm', 'c'):
            s = replace(schedule_for('bf16', 4, self.lanes), panel_rows=self.lanes * 4,
                        za_pack=True, tile=(self.lanes * 2, self.lanes * 2, 32),
                        reduction_unroll=2, load_ahead=1, packed_layout='tile-interleaved')
            exe = self.compiler.build(kernel, backend=backend, schedule=s)
            saved = ctl.aks_read_fpcr()
            try:
                setting = ctl.aks_write_fpcr(saved | 8194)
                np.testing.assert_array_equal(exe(a=a, b=b)[0].view('u4'), expected.view('u4'))
                self.assertEqual(ctl.aks_read_fpcr(), setting)
            finally: ctl.aks_write_fpcr(saved)

    def test_shared_preparation_and_aot_with_direct_rhs(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        shape = (193, 65, 67)
        kernel = make_kernel(*shape, 'bf16')
        values = PackedTraversalNativeTests.inputs(self, shape, 'bf16')
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            for direct in (False, True):
                s = replace(schedule_for('bf16', 4, self.lanes), panel_rows=self.lanes * 4,
                            tile=(self.lanes * 2, self.lanes * 2, 32), za_pack=True, direct_rhs=direct,
                            threads=2, shared_packing=True, task_shape=(96, 64))
                for backend in ('llvm', 'c'):
                    exe = self.compiler.build(kernel, backend=backend, schedule=s, pool=pool)
                    path = self.root / f'row-panel-{direct}-{backend}'
                    export_bundle(exe, path)
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                        loaded = OperatorBundle(path).load(pool=pool)
                        self.assertEqual(loaded.schedule.panel_rows, self.lanes * 4)
                        call = loaded.prepare_launch(**values)
                        for value in (1, -2):
                            values['a'].fill(value)
                            values['b'].fill(value + 3)
                            np.testing.assert_array_equal(call()[0], kernel.interpret(**values)[0])


if __name__ == '__main__': unittest.main()
