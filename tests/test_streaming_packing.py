from dataclasses import replace
import os
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction
from aks.preparation import validate_preparations
from aks.sme_outline import coalesce_preparation, stream_regions
from tests.test_scan import instructions
from tests import test_fp32_grid as grids
from tests.test_fp32_za_pack import NativeFP32ZAPackTests as _NativeZAPackTests


class StreamingPackingTests(unittest.TestCase):
    def test_schedule_contract(self):
        base = Schedule(matrix_engine='sme', za_pack=True)
        self.assertNotIn('streaming_packing', base.to_dict())
        schedule = replace(base, streaming_packing=True)
        self.assertEqual(Schedule(**schedule.to_dict()), schedule)
        self.assertTrue(replace(schedule, threads=2).child_schedule().streaming_packing)
        for change in (dict(streaming_packing=1), dict(za_pack=False), dict(panel_columns=32),
                       dict(panel_rows=32), dict(cache_block=(32,32,32))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(schedule, **change)
        a, b = input_tensor('a', (8,8), 'f16'), input_tensor('b', (8,8), 'f16')
        with self.assertRaises(NotImplementedError):
            lower_sme(Kernel('half', a @ b), schedule, grids.target())

    def test_coalesced_region_and_workspace(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for shape in ((19,37,23), (1,1,1), (7,9,0), (0,9,7)):
                for packed in (False, True):
                    base = Schedule(matrix_engine='sme', tile=(lanes,4*lanes,7), za_pack=True, pack_rhs=packed)
                    kernel = grids.make_kernel(shape, True)
                    old = lower_sme(kernel, base, grids.target(bits))
                    new = lower_sme(kernel, replace(base, streaming_packing=True), grids.target(bits))
                    validate_preparations(new)
                    self.assertEqual(old.workspace_bytes, new.workspace_bytes)
                    self.assertEqual(old.allocations, new.allocations)
                    self.assertEqual(old.body, new.body)
                    self.assertEqual([r.layout for r in old.preparations], [r.layout for r in new.preparations])
                    emitted = coalesce_preparation(new)
                    self.assertFalse(emitted.setup)
                    self.assertFalse(stream_regions(emitted))
                    self.assertFalse(any(i.op in ('pack_load4','pack_store4','shuffle4')
                                         for i in instructions(emitted.body)))
                    for emitter in (ArmCEmitter, ArmLLVMEmitter):
                        code = emitter().emit(new)
                        self.assertNotIn('aks_sme_panel_', code)
                    self.assertIs(coalesce_preparation(old), old)

    def test_shared_strided_and_outlined_emission(self):
        from aks.shared_launch import lower_shared
        from aks.preparation_lowering import emit_preparation_stage
        for order in ('source', 'panel', 'panel-split'):
            schedule = Schedule(matrix_engine='sme', tile=(32,32,7), za_pack=True, streaming_packing=True,
                                pack_rhs=True, packing_order=order, outline_tiles=True, output_layout='strided')
            kernel = grids.make_kernel((65,67,17), True)
            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                emitter().emit(lower_sme(kernel, schedule, grids.target()))
            stages = lower_shared(kernel, replace(schedule, threads=2, shared_packing=True, task_shape=(48,48)), grids.target())
            for stage in stages.producers + stages.consumers:
                for backend in ('llvm','c'):
                    emit_preparation_stage(stage, backend)

    def test_nonstreaming_instruction_rejected(self):
        program = lower_sme(grids.make_kernel((19,37,23)),
            Schedule(matrix_engine='sme', za_pack=True, streaming_packing=True), grids.target())
        program.setup.append(Instruction('pack_load4'))
        for emitter in (ArmCEmitter, ArmLLVMEmitter):
            with self.assertRaisesRegex(ValueError, 'non-streaming vector'):
                emitter().emit(program)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME machine')
class NativeStreamingPackingTests(_NativeZAPackTests):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from aks.runtime import Compiler
        cls.root = cls.root / 'streaming-packing'
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')

    def setUp(self):
        original = self.compiler.build
        self.control_build = original
        def build(*args, **kwargs):
            schedule = kwargs.get('schedule')
            if schedule is not None:
                kwargs['schedule'] = replace(schedule, za_pack=True, streaming_packing=True)
            return original(*args, **kwargs)
        redirect = patch.object(self.compiler, 'build', side_effect=build)
        redirect.start()
        self.addCleanup(redirect.stop)


del _NativeZAPackTests

if __name__ == '__main__':
    unittest.main()
