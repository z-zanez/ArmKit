from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import ExecutionResources, TensorType, jit
from aks.execution_bounds import grid_execution_bounds
from aks.logical_tile_plans import inspect_resources
from aks.lowering import Instruction
from examples.source_block_attention import attention
from test_candidate_plan_reuse import compiler
from test_fp32_stream_policy import TARGET


class GroupedCostCoverageTests(unittest.TestCase):
    def test_grouping_keeps_logical_expression_count(self):
        types = tuple(TensorType((768, 320, 64), dtype)
                      for dtype in ('bf16', 'bf16', 'bf16', 'f32'))
        target = replace(TARGET, features=(*TARGET.features, 'sme-b16f32'))
        with jit(attention, compiler=compiler(),
                 resources=ExecutionResources(target, 32, 768 << 10), backend='llvm') as function:
            bound, _, _ = function._bind_artifact(types, dict(query_rows=160, key_rows=320,
                probability_dtype='bf16', exp_approximation='nonpositive-table'))
            original = inspect_resources(function, bound, (2, 768), program_grouping='original')
            grouped = inspect_resources(function, bound, (2, 768))
        self.assertEqual(original['source_matrix_expressions'], 2)
        self.assertEqual(grouped['source_matrix_expressions'], 2)
        self.assertNotEqual(original['physical_grid'], grouped['physical_grid'])

    def test_large_straight_line_stage_is_counted_without_execution(self):
        program = SimpleNamespace(kernel=SimpleNamespace(inputs=()), workspace_bytes=0,
            setup=(), body=tuple(Instruction('arm_mopa') for _ in range(21000)))
        with patch('aks.execution_bounds._grid_programs', return_value=[('compute', program, 3, None, None)]), \
             patch('aks.candidate_storage.access_windows', return_value={}):
            work = grid_execution_bounds(None, None, None, None, None, TARGET, 'llvm', (3,))
        self.assertEqual(work['operations']['arm_mopa'], dict(lower=63000, upper=63000))

if __name__ == '__main__':
    unittest.main()
from dataclasses import replace
