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


class ZAPackTests(unittest.TestCase):
    def test_contract(self):
        self.assertNotIn('za_pack', Schedule().to_dict())
        s = replace(schedule_for('bf16'), za_pack=True, threads=2)
        self.assertEqual(s, Schedule(**s.to_dict()))
        self.assertTrue(s.child_schedule().za_pack)
        for args in (dict(za_pack=1), dict(za_pack=True)):
            with self.assertRaises(ValueError): Schedule(**args)
        for dtype in ('i8',):
            with self.assertRaisesRegex(NotImplementedError, 'raw FP16, BF16 or FP32'):
                lower_sme(make_kernel(32, 64, 64, dtype), replace(schedule_for(dtype), za_pack=True), target())

    def test_workspace_and_emitters(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for dtype in ('f16', 'bf16'):
                for shape in ((lanes * 2 + 1, lanes * 8 + 1, lanes * 4 + 1), (17, 65, 0), (0, 5, 3)):
                    for direct in (False, True):
                        s = replace(schedule_for(dtype, 4, lanes), panel_columns=lanes * 4,
                                    packed_layout='tile-interleaved', direct_rhs=direct)
                        k = make_kernel(*shape, dtype)
                        old, new = lower_sme(k, s, target(bits)), lower_sme(k, replace(s, za_pack=True), target(bits))
                        self.assertEqual(old.workspace_bytes, new.workspace_bytes)
                        self.assertEqual(old.allocations, new.allocations)
                        self.assertEqual([p.layout for p in old.preparations], [p.layout for p in new.preparations])
                        validate_preparations(new)
                        for emitter, markers in (
                                (ArmCEmitter, ('svread_ver_za32_s32', 'svst1_ver_za32')),
                                (ArmLLVMEmitter, ('llvm.aarch64.sme.read.vert.nxv4i32',
                                                  'llvm.aarch64.sme.st1w.vert'))):
                            source = emitter().emit(new)
                            if all(shape):
                                self.assertTrue(any(marker in source for marker in markers))
                            self.assertNotIn('cblas', source)

    def test_shared_producer_streaming(self):
        from aks.shared_launch import lower_shared
        from aks.preparation_lowering import emit_preparation_stage
        for direct in (False, True):
            k = make_kernel(65, 129, 65, 'bf16')
            s = replace(schedule_for('bf16'), za_pack=True, direct_rhs=direct,
                        threads=2, shared_packing=True, task_shape=(32, 64))
            stages = lower_shared(k, s, target())
            self.assertTrue(any(stream_regions(stage.program) for stage in stages.producers))
            for stage in stages.producers + stages.consumers:
                for backend in ('llvm', 'c'): emit_preparation_stage(stage, backend)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME and BF16 dtype provider')
class NativeZAPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_packed_layout import PackedLayoutNativeTests
        PackedLayoutNativeTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_types_tails_strides_and_guards(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        for dtype in ('f16', 'bf16'):
            for shape in ((32, 128, 64), (33, 129, 67), (1, 1, 1), (17, 65, 0), (0, 5, 3)):
                values = PackedTraversalNativeTests.inputs(self, shape, dtype, False, True)
                kernel = make_kernel(*shape, dtype, epilogue=True)
                for backend in ('llvm', 'c'):
                    for direct in (False, True):
                        s = replace(schedule_for(dtype, 4, self.lanes), za_pack=True, direct_rhs=direct,
                                    panel_columns=self.lanes * 4, workspace_reuse=True,
                                    packed_layout='tile-interleaved', output_layout='strided')
                        exe = self.compiler.build(kernel, backend=backend, schedule=s)
                        for layout in ('contiguous', 'transposed', 'negative'):
                            inputs = {n: (v.T.copy().T if layout == 'transposed' and v.ndim == 2 else
                                          v[:, ::-1] if layout == 'negative' and v.ndim == 2 else v)
                                      for n, v in values.items()}
                            before = {n: v.copy() for n, v in inputs.items()}
                            backing = np.full((shape[0] * 2 + 2, shape[1] * 2 + 2), 12345, 'f4')
                            out = backing[1:-1:2, 1:-1:2][:, ::-1]
                            work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                            exe(**inputs, outputs=(out,), workspace=work[64:-64])
                            np.testing.assert_array_equal(out.view('u4'), kernel.interpret(**inputs)[0].view('u4'))
                            np.testing.assert_array_equal(backing[::2], 12345)
                            np.testing.assert_array_equal(backing[:, ::2], 12345)
                            np.testing.assert_array_equal(work[:64], 165)
                            np.testing.assert_array_equal(work[-64:], 165)
                            for name in inputs: np.testing.assert_array_equal(inputs[name], before[name])

    def test_bitwise_packing_and_fpcr(self):
        import ctypes
        from aks import bfloat16_dtype
        from tests.test_bfloat16_sme import reference
        rng = np.random.default_rng(73105)
        a = rng.integers(0, 65536, (33, 67), dtype='u2').view(bfloat16_dtype())
        b = rng.integers(0, 65536, (130, 67), dtype='u2').view(bfloat16_dtype())
        ai, bi = input_tensor('a', a.shape, 'bf16'), input_tensor('b', b.shape, 'bf16')
        kernel = Kernel('za_pack_view', ai @ bi[1:130:2, :].T)
        ctl = ctypes.CDLL(os.environ['AKS_BFLOAT_SME_CONTROL'])
        ctl.aks_read_fpcr.restype = ctypes.c_uint64
        ctl.aks_write_fpcr.argtypes = [ctypes.c_uint64]
        ctl.aks_write_fpcr.restype = ctypes.c_uint64
        expected = reference(a, b[1:130:2, :].T)
        for backend in ('llvm', 'c'):
            for layout in ('panel-major', 'tile-interleaved'):
                s = replace(schedule_for('bf16', 4, self.lanes), packed_layout=layout,
                            tile=(self.lanes * 2, self.lanes * 2, 32))
                old = self.compiler.build(kernel, backend=backend, schedule=s)
                new = self.compiler.build(kernel, backend=backend, schedule=replace(s, za_pack=True))
                self.assertEqual(new.workspace_bytes, old.workspace_bytes)
                buffers = [np.zeros(new.workspace_bytes, 'u1') for _ in range(2)]
                saved = ctl.aks_read_fpcr()
                try:
                    setting = ctl.aks_write_fpcr(saved | 8194)
                    for exe, buffer in zip((old, new), buffers):
                        output = exe(a=a, b=b, workspace=buffer)[0]
                        self.assertEqual(ctl.aks_read_fpcr(), setting)
                        np.testing.assert_array_equal(output.view('u4'), expected.view('u4'))
                    np.testing.assert_array_equal(*buffers)
                finally: ctl.aks_write_fpcr(saved)

    def test_shared_and_aot(self):
        from tests.test_packed_traversal import PackedTraversalNativeTests
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        shape = (65, 129, 65)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            for dtype in ('f16', 'bf16'):
                inputs = PackedTraversalNativeTests.inputs(self, shape, dtype)
                kernel = make_kernel(*shape, dtype)
                for direct in (False, True):
                    s = replace(schedule_for(dtype, 4, self.lanes), za_pack=True, direct_rhs=direct,
                                threads=2, shared_packing=True, task_shape=(32, 64))
                    for backend in ('llvm', 'c'):
                        exe = self.compiler.build(kernel, backend=backend, schedule=s, pool=pool)
                        path = self.root / f'za-pack-{dtype}-{direct}-{backend}'
                        export_bundle(exe, path)
                        with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT recompiled')):
                            loaded = OperatorBundle(path).load(pool=pool)
                            self.assertTrue(loaded.schedule.za_pack)
                            call = loaded.prepare_launch(**inputs)
                            for value in (1, -2):
                                inputs['a'].fill(value)
                                inputs['b'].fill(value + 3)
                                np.testing.assert_array_equal(call()[0], kernel.interpret(**inputs)[0])


if __name__ == '__main__': unittest.main()
