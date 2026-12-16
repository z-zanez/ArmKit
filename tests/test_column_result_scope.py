"""Wide column exports depend on dataflow from the matrix result."""
import unittest

from aks import Kernel, input_tensor
from aks.grid_shared_packing import lower
from aks.vector_phases import walk
from test_fp32_stream_policy import graph, TARGET


class ColumnResultScopeTests(unittest.TestCase):
    def test_only_a_connected_approximate_map_activates_wide_exports(self):
        for main, side, expected in ((None,None,False), (None,'nonpositive-linear',False),
                                     ('nonpositive-linear',None,True)):
            with self.subTest(main=main, side=side):
                base,schedule,grid = graph(192,64,48,mode=main)
                value = input_tensor('independent', (), 'f32')
                value = value * .5 if side is None else value.exp(approximation=side)
                plan = lower(Kernel('projection',(*base.outputs,value)),schedule,TARGET,grid,domain_workers=2)
                self.assertIsNotNone(plan)
                ops = tuple(walk(plan.computation.body))
                for key in ('column_register_extrema','fp32_map_pipeline'):
                    self.assertEqual(any(i.attrs.get(key) for i in ops),expected)
