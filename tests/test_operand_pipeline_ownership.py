from types import SimpleNamespace
import unittest

from aks import BlockPolicy, Schedule, input_tensor
from aks.region_sme import RegionSMELowerer


class OperandPipelineOwnershipTests(unittest.TestCase):
    def test_local_and_shared_operands_respect_explicit_depth(self):
        for dtype in ('bf16', 'f16'):
            for depth in (64, 128):
                left = input_tensor('left', (32, depth), dtype)
                right = input_tensor('right', (depth, 32), dtype)
                product = left @ right
                choice = SimpleNamespace(tile=(32, 32, 32), pipeline_depth=3)
                driver = SimpleNamespace(active_block_region=SimpleNamespace(matrix_for=lambda node: choice),
                    automatic_blocks=True, resident_matrices={},
                    matrix_schedule=Schedule(matrix_engine='sme'),
                    packed_read_operands={right: 128}, shared_slots={},
                    block_plan=SimpleNamespace(policy=BlockPolicy()))
                self.assertTrue(RegionSMELowerer._product_schedule(driver, product).k_pipeline)
                driver.shared_slots = {128: object()}
                self.assertEqual(RegionSMELowerer._product_schedule(driver, product).k_pipeline,
                                 depth >= 128)
                driver.block_plan.policy = BlockPolicy(pipeline=3)
                self.assertTrue(RegionSMELowerer._product_schedule(driver, product).k_pipeline)


if __name__ == '__main__':
    unittest.main()
