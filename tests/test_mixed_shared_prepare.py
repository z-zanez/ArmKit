"""Mixed BF16 matrix execution may share a pure FP32 packing stage."""
from dataclasses import replace
import unittest

from aks import Kernel, Target, input_tensor
from aks.grid_shared_launch import stage_sources
from aks.grid_shared_packing import lower
from test_auto_schedule import offline_compiler
from test_fp32_stream_policy import graph, TARGET


class MixedPreparationTests(unittest.TestCase):
    def test_bfloat_side_product_does_not_invalidate_float_preparation(self):
        main, schedule, grid = graph(192, 64, 48)
        x = input_tensor('x', (16, 32), 'bf16')
        w = input_tensor('w', (32, 16), 'bf16')
        kernel = Kernel('mixed', (*main.outputs, x @ w))
        target = Target('aarch64-linux-gnu',
                        features=(*TARGET.features, 'sme-b16f32', 'sve-bf16'),
                        sve_bits=512, sme_bits=512)
        plan = lower(kernel, replace(schedule, bf16_mode='sme-standard'),
                     target, grid, domain_workers=2)
        self.assertIsNotNone(plan)
        self.assertTrue(any(r.layout is not None and r.value.dtype.value == 'f32'
                            for r in plan.reads))
        for backend in ('c', 'llvm'):
            with self.subTest(backend=backend):
                self.assertEqual(len(list(stage_sources(plan, offline_compiler(), backend, target))),
                                 len(plan.reads) + 1)
