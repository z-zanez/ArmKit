import os
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, input_tensor, jit
from aks.auto_schedule import _default_schedule
from aks.runtime import Compiler
from aks.fma_reference import reference_fma
from test_auto_schedule import TARGET, offline_compiler
from test_fma import assert_bits, cases
from test_pointwise_fma import muladd

class PointwiseFmaGeometryTests(unittest.TestCase):
    def test_geometry_unchanged_by_contraction(self):
        for backend in ('llvm','c'):
            for n in (1,7,16,17,63,127,128,129,255,256,257,4096,1048576):
                x,y,z=(input_tensor(k,(n,)) for k in ('x','y','z'))
                for expr in (x*input_tensor('alpha',())+y,x*y+z):
                    kernel=Kernel('product_add',expr)
                    with patch('aks.pointwise_fma.operands',return_value=None):
                        old=_default_schedule(kernel,compiler=offline_compiler(),target=TARGET,backend=backend)
                    new=_default_schedule(kernel,compiler=offline_compiler(),target=TARGET,backend=backend)
                    self.assertEqual(new.tile,old.tile)
                    self.assertEqual(new.vector_loop,old.vector_loop)
                    from aks.pointwise_groups import uses_groups
                    grouped=uses_groups(kernel,old,16)
                    self.assertEqual(new.math_mode,'fast' if grouped else 'strict')
                    if not grouped:self.assertEqual(new,old)
                    _,flags,_=offline_compiler()._source(kernel,backend,new,TARGET)
                    self.assertNotIn('-ffast-math',flags)

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','requires allocated LX2')
    def test_short_masks_fma_bits(self):
        compiler=Compiler()
        for backend in ('llvm','c'):
            for n in (1,15,17,63,127):
                original=tuple(np.resize(a,(n,)).astype('f4') for a in cases('f4'))
                for arrays in (original,tuple(a[::-1] for a in original)):
                    with np.errstate(all='ignore'):
                        expected=arrays[0]*arrays[1]+arrays[2]
                    with jit(muladd,compiler=compiler,backend=backend) as fn:
                        assert_bits(self,fn(*arrays),expected)
