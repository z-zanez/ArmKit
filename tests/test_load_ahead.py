from dataclasses import replace
import importlib.util
import os
import unittest

from aks import Schedule
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from tests import test_packed_grid as grid_tests
from tests.test_packed_traversal import make_kernel, schedule_for, target
from tests.test_packed_unroll import canonical_setup, matrix_trace


class LoadAheadTests(unittest.TestCase):
    def test_schedule_and_tuning(self):
        from aks import packed_gemm_candidates, schedule_candidates
        self.assertNotIn('load_ahead', Schedule().to_dict())
        base = packed_gemm_candidates(target(), 'bf16', bf16_mode='sme-standard', za_tiles=(4,))
        configs = schedule_candidates(base, axes={'reduction_unroll': (4,), 'load_ahead': (0, 1, 2)})
        self.assertEqual([c.schedule.load_ahead for c in configs], [0, 1, 2])
        for ahead in (1, 2, 3):
            schedule = Schedule(matrix_engine='sme', reduction_unroll=4, load_ahead=ahead, threads=2)
            self.assertEqual(Schedule(**schedule.to_dict()), schedule)
            self.assertEqual(schedule.child_schedule().load_ahead, ahead)
        for value in (True, -1, 4, 1.0, '1'):
            with self.assertRaises(ValueError): Schedule(matrix_engine='sme', reduction_unroll=4, load_ahead=value)
        with self.assertRaises(ValueError): Schedule(matrix_engine='sme', load_ahead=1)
        with self.assertRaises(ValueError): Schedule(matrix_engine='sme', reduction_unroll=2, load_ahead=2)

    def test_order_and_packing(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for dtype in ('i8', 'f16', 'bf16'):
                for shape in ((lanes * 2 + 1, lanes * 2 + 1, 35), (1, 1, 3), (5, 7, 0), (0, 7, 3)):
                    kernel = make_kernel(*shape, dtype)
                    for order in ('row-major', 'column-major'):
                        schedule = replace(schedule_for(dtype, 4, lanes), tile=(lanes * 2, lanes * 2, 32),
                                           tile_order=order, reduction_unroll=4)
                        reference = lower_sme(kernel, schedule, target(bits))
                        for ahead in (1, 2):
                            candidate = lower_sme(kernel, replace(schedule, load_ahead=ahead), target(bits))
                            self.assertEqual(matrix_trace(candidate), matrix_trace(reference))
                            self.assertEqual(canonical_setup(candidate.setup), canonical_setup(reference.setup))
                            self.assertEqual(candidate.workspace_bytes, reference.workspace_bytes)
                            for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(candidate)

    def test_loads_precede_ordered_products(self):
        kernel = make_kernel(64, 64, 32, 'bf16')
        base = replace(schedule_for('bf16'), tile=(32, 32, 32), reduction_unroll=4)
        for ahead in (0, 1, 2):
            program = lower_sme(kernel, replace(base, load_ahead=ahead), target())
            events = [ins.op for ins in grid_tests.instructions(program.body)
                      if ins.op in ('arm_load_bf16', 'arm_mopa_bf16')]
            self.assertEqual(events.index('arm_mopa_bf16'), 4 * (ahead + 1))

    def test_single_row_order(self):
        for dtype in ('i8', 'f16', 'bf16'):
            kernel = make_kernel(32, 128, 35, dtype)
            base = replace(schedule_for(dtype), reduction_unroll=4)
            reference = lower_sme(kernel, base, target())
            for ahead in (1, 2):
                candidate = lower_sme(kernel, replace(base, load_ahead=ahead), target())
                self.assertEqual(matrix_trace(candidate), matrix_trace(reference))
                self.assertEqual(canonical_setup(candidate.setup), canonical_setup(reference.setup))

    def test_live_operand_bound_and_complete_consumption(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for mr, nr in ((1, 4), (2, 2), (4, 1)):
                kernel = make_kernel(mr * 16, nr * 16, 35, dtype)
                for unroll in (2, 4, 8):
                    for ahead in range(1, min(4, unroll)):
                        schedule = replace(schedule_for(dtype), tile=(mr * 16, nr * 16, 32),
                                           reduction_unroll=unroll, load_ahead=ahead)
                        program = lower_sme(kernel, schedule, target())
                        live, loaded, peak = {}, 0, 0
                        for ins in grid_tests.instructions(program.body):
                            if ins.op in ('arm_load_i8', 'arm_load_f16', 'arm_load_bf16'):
                                # A participates in nr products, B in mr products.
                                live[ins.result.name] = nr if loaded % (mr + nr) < mr else mr
                                loaded += 1
                                peak = max(peak, len(live))
                            elif ins.op == 'arm_mopa_' + dtype:
                                for operand in ins.args[2:]:
                                    self.assertIn(operand.name, live)
                                    live[operand.name] -= 1
                                    if not live[operand.name]:
                                        del live[operand.name]
                        self.assertEqual(live, {})
                        self.assertEqual(peak, (ahead + 1) * (mr + nr))

    def test_fp32_supported_and_scaled_products_rejected(self):
        schedule = replace(schedule_for('i8'), reduction_unroll=4, load_ahead=1)
        from tests.test_fp32_grid import target as fp32_target
        lower_sme(make_kernel(17, 19, 35, 'f32'), schedule, fp32_target())
        with self.assertRaises(NotImplementedError):
            lower_sme(make_kernel(17, 19, 35, 'i8', grouped=True), schedule, target())


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME and BF16 provider')
class LoadAheadNativeTests(grid_tests.PackedGridNativeTests):
    def check(self, shape, dtype, **kwargs):
        kwargs['unroll'] = 4
        kwargs['grids'] = ((1, 4), (2, 2), (4, 1))
        for ahead in (1, 2):
            super().check(shape, dtype, load_ahead=ahead, **kwargs)


if __name__ == '__main__': unittest.main()
