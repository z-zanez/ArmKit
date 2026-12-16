import unittest
from unittest.mock import patch
from aks import TensorType,ExecutionResources,jit
from aks.logical_tile_plans import _inspect_execution,inspect_plan
from test_candidate_plan_reuse import compiler
from test_auto_schedule import TARGET
from test_half_logical_selection import FUNCTIONS

class BoundsTests(unittest.TestCase):
    def test_encloses_full_counts_and_separate_cache(self):
        for backend in ('c','llvm'):
            for rows in (64,128):
                function,grid=FUNCTIONS['right']
                types=tuple(TensorType(s,t) for s,t in zip(((7,433,289),(7,81,289),(7,81,433)),('f32','f16','f32')))
                with jit(function,compiler=compiler(),resources=ExecutionResources(TARGET,32,768<<10),backend=backend) as fn:
                    bound,_,schema=fn[grid]._bind_for_grid(types,dict(rows=rows,precision='f16'),artifact=True)
                    launch=fn[grid]._resolve(schema)
                    lean=_inspect_execution(fn,bound,launch)
                    full=inspect_plan(fn,bound,launch)
                    for key in ('memory','active_worker_workspace_bytes','compute_tasks','physical_grid'):
                        self.assertEqual(lean[key],full[key])
                    old=full['lowered_work']['operations'];new=lean['lowered_work']['operations']
                    self.assertIsNotNone(old);self.assertIsNotNone(new)
                    for key,value in old.items():
                        if not key.startswith('arm_'):continue
                        actual=new.get(key,dict(lower=0,upper=0))
                        self.assertLessEqual(actual['lower'],value['lower'],key)
                        if actual['upper'] is not None:
                            self.assertIsNotNone(value['upper'],key)
                            self.assertGreaterEqual(actual['upper'],value['upper'],key)
                    with patch('aks.execution_bounds.grid_execution_bounds',side_effect=AssertionError('recomputed')):
                        self.assertEqual(_inspect_execution(fn,bound,launch),lean)
if __name__=='__main__':unittest.main()
