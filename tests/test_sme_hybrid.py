from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Schedule
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.auto_schedule import _default_serial_preparation
from aks.sme_hybrid import eligible
from aks.work_profile import _compute_work
from tests.test_fp32_grid import make_kernel, target
from tests.test_scan import instructions


class HybridFP32Tests(unittest.TestCase):
    def test_internal_schedule_round_trip(self):
        base = Schedule(matrix_engine='sme')
        self.assertNotIn('_hybrid_fp32', base.to_dict())
        hybrid = replace(base, _hybrid_fp32=True)
        self.assertEqual(Schedule(**hybrid.to_dict()), hybrid)
        for change in ({'_hybrid_fp32': 1}, {'threads': 2}, {'math_mode': 'fast'},
                       {'tile_group': (2, 2)}, {'reduction_unroll': 4}, {'k_pipeline': True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(hybrid, **change)

    def test_shape_and_target_guards(self):
        schedule = Schedule(matrix_engine='sme')
        for shape in ((17,16,16), (35,32,32), (52,64,32), (68,128,512)):
            self.assertTrue(eligible(make_kernel(shape), schedule, target()))
        for shape in ((16,32,32), (21,32,32), (80,32,32), (19,129,32), (19,32,513), (19,32,0)):
            self.assertFalse(eligible(make_kernel(shape), schedule, target()))
        self.assertFalse(eligible(make_kernel((19,32,32)), schedule, target(256)))
        self.assertFalse(eligible(make_kernel((19,32,32), True), schedule, target()))

    def test_default_selection_without_profiling(self):
        compiler = SimpleNamespace(inspect=lambda *a, **kw: SimpleNamespace(workspace_bytes=4096))
        kernel = make_kernel((19,32,32))
        result = _default_serial_preparation(kernel, Schedule(matrix_engine='sme'),
            compiler=compiler, target=target(), backend='llvm')
        self.assertTrue(result._hybrid_fp32)
        self.assertTrue(result.za_pack and result.streaming_packing)

    def test_shared_operands_and_work_counts(self):
        kernel = make_kernel((35,32,32))
        schedule = Schedule(matrix_engine='sme', _hybrid_fp32=True, za_pack=True,
                            streaming_packing=True)
        program = lower_sme(kernel, schedule, target())
        ops = list(instructions(program.body))
        self.assertEqual(sum(i.op == 'arm_mopa' for i in ops), 4)
        self.assertEqual(sum(i.op == 'arm_fma' for i in ops), 6)
        for emitter in (ArmCEmitter, ArmLLVMEmitter):
            emitter().emit(program)
        work = _compute_work(kernel, schedule, target())
        self.assertEqual(work['sme_outer_products'], 4 * 32)
        self.assertEqual(work['za_row_exports'], 32 * 2)
        self.assertEqual(work['output_vector_stores'], 35 * 2)


if __name__ == '__main__':
    unittest.main()
