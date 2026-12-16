"""Resource screening and full inspection share execution decisions."""
import unittest
from unittest.mock import patch
from aks import ExecutionResources, TensorType, jit
from aks.grid_budget import GridPlanningBudget, GridStorage
from aks.logical_tile_plans import inspect_plan, inspect_resources
from examples.source_block_attention import attention
from test_candidate_plan_reuse import compiler
from test_fp32_stream_policy import TARGET


class ResourcePlanTests(unittest.TestCase):
    def test_exact_subset_without_emission_diagnostics(self):
        comp=compiler()
        for backend in ('c','llvm'):
            for shape,tiles in (((4,65,32),(32,32)),((8,768,64),(64,48))):
                with self.subTest(backend=backend,shape=shape), jit(attention,compiler=comp,
                        resources=ExecutionResources(TARGET,2,768<<10),backend=backend) as fn:
                    types=(TensorType(shape),)*4
                    bound,_,_=fn._bind_artifact(types,dict(query_rows=tiles[0],key_rows=tiles[1],
                        probability_dtype='f32',exp_approximation='nonpositive-linear'))
                    grid=((shape[1]+tiles[0]-1)//tiles[0],shape[0])
                    with patch('aks.lowered_work.grid_work',side_effect=AssertionError('work diagnostics')):
                        light=inspect_resources(fn,bound,grid)
                    full=inspect_plan(fn,bound,grid)
                    self.assertNotIn('lowered_work',light)
                    self.assertEqual(light,{key:full[key] for key in light})
                    self.assertIn('numerical_source_hashes',full)
                    with patch('aks.compiler_pipeline.plan_source',side_effect=AssertionError('replanned')):
                        self.assertEqual(inspect_resources(fn,bound,grid),light)
                        self.assertEqual(inspect_plan(fn,bound,grid),full)
                    light['memory'].clear()
                    self.assertTrue(inspect_resources(fn,bound,grid)['memory'])

    def test_storage_budget_and_original_grouping(self):
        comp=compiler()
        with jit(attention,compiler=comp,resources=ExecutionResources(TARGET,2,768<<10),backend='c') as fn:
            bound,_,_=fn._bind_artifact((TensorType((4,129,32)),)*4,
                dict(query_rows=32,key_rows=32,probability_dtype='f32',
                     exp_approximation='nonpositive-linear'))
            for grouping in ('auto','original'):
                for storage in (GridStorage(True,2,True),GridStorage(False,2,False)):
                    options=dict(program_grouping=grouping,storage=storage,shared_runtime=False)
                    light=inspect_resources(fn,bound,(5,4),**options)
                    full=inspect_plan(fn,bound,(5,4),**options)
                    self.assertEqual(light,{key:full[key] for key in light})
            with self.assertRaisesRegex(ValueError,'budget'):
                inspect_resources(fn,bound,(5,4),planning_budget=GridPlanningBudget(0))
            with self.assertRaisesRegex(ValueError,'workers'):
                inspect_resources(fn,bound,(5,4),storage=GridStorage(True,3,True))
            with self.assertRaisesRegex(ValueError,'grouping'):
                inspect_resources(fn,bound,(5,4),program_grouping='invalid')


if __name__=='__main__':unittest.main()
