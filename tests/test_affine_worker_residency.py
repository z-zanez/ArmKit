"""The same local affine computation may be partitioned by the DSL or its caller."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, input_tensor
from aks.runtime import Compiler
from aks.target import Target
from aks.weighted_neighborhood import preferred_outer_product


def field_difference(a, weights, rows, cols):
    # An asymmetric two-row filter, including a gap between horizontal offsets.
    values = [a[y:y+rows, x:x+cols] * weights[i]
              for i, (y, x) in enumerate(((0,0), (1,0), (0,2), (1,2),
                                          (0,3), (1,3)))]
    return sum(values[1:], values[0])


def graph(rows, cols):
    a = input_tensor('a', (rows+1, cols+3), 'f64')
    w = input_tensor('w', (6,), 'f64')
    return Kernel('directional_filter', field_difference(a, w, rows, cols))


class LocalPlanTests(unittest.TestCase):
    def test_external_slice_uses_same_private_cache_budget(self):
        target = Target('aarch64-linux-gnu', features=('sve','sme','sme-f64f64','sme-fa64'),
                        sve_bits=512, sme_bits=512)
        rows, cols = 40, 704
        bytes_used = 8 * ((rows+1)*(cols+3) + rows*cols)
        capacity = (4*bytes_used + 2)//3
        with patch('aks.weighted_neighborhood.private_l2_bytes', return_value=capacity):
            for workers in (1, 4):
                plan = preferred_outer_product(graph(workers*rows, cols), target, workers=workers)
                self.assertEqual(plan.matrix_engine, 'sme')
        with patch('aks.weighted_neighborhood.private_l2_bytes', return_value=capacity-1):
            self.assertIsNone(preferred_outer_product(graph(rows, cols), target, workers=1))

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','requires LX2')
    def test_padded_and_reversed_views(self):
        rows, cols = 40, 704
        rng = np.random.default_rng(884)
        src = rng.normal(size=(rows+1, cols+11))
        w = rng.normal(size=6)
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'directional')
        k = graph(rows,cols)
        plan = preferred_outer_product(k, Target.host())
        self.assertIsNotNone(plan)
        for backend in ('c','llvm'):
            op = compiler.build(k, backend=backend, target=Target.host(),
                                schedule=replace(plan,output_layout='strided'))
            for step in (1,-1):
                a = src[:,:cols+3][:,::step]
                storage = np.full((rows+2, cols+5), 71.0)
                out = storage[1:-1,1:1+cols][:,::step]
                op.prepare(a=a, w=w, outputs=(out,))()
                np.testing.assert_allclose(out,field_difference(a,w,rows,cols),atol=1e-13,rtol=1e-13)
                self.assertTrue(np.all(storage[[0,-1],:]==71))
                self.assertTrue(np.all(storage[1:-1,0]==71))
                self.assertTrue(np.all(storage[1:-1,cols+1:]==71))
