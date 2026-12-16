"""Half output keeps the established vector-exp accuracy contract."""
import os
import unittest
import numpy as np
from aks import input_tensor
from aks.source_memory import buffer_input
from test_atomic_memory import host_function
from test_source_memory import invoke_program
from test_sve_reference_half import program
from test_f16_cast_store import cast_write


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class CastStoreExpTests(unittest.TestCase):
    def test_range_special_values_masks_and_half_rounding(self):
        width=8193
        rng=np.random.default_rng(26111062)
        x=rng.uniform(-1800,1200,width).astype('f4')
        x[:9]=[0.,-0.,np.inf,-np.inf,np.nan,1109.,-1734.,-10300.,8872.]
        graph=cast_write.trace(buffer_input('buffer',(width,),'f16'),
            input_tensor('origin',(),'i32'),input_tensor('values',(width,)),
            input_tensor('mask',(width,),'bool'),1,'f16',True)
        lowered=program(graph)
        for backend in ('c','llvm'):
            with host_function(lowered,backend) as function:
                function.workspace_owner=np.empty((lowered.workspace_bytes+7)//8,'f8')
                for active in ('all','partial','none'):
                    mask=np.ones(width,bool)
                    if active=='partial':mask[::3]=False
                    if active=='none':mask[:]=False
                    buffer=np.full(width,-2.,'f2')
                    status,_=invoke_program(function,graph,dict(buffer=buffer,
                        origin=np.array(0,'i4'),values=x,mask=mask))
                    self.assertEqual(status,0)
                    with np.errstate(all='ignore'):
                        expected=np.exp((x*np.float32(.01)).astype('f8')).astype('f2')
                    np.testing.assert_array_equal(np.isnan(buffer[mask]),np.isnan(expected[mask]))
                    np.testing.assert_array_equal(np.isposinf(buffer[mask]),np.isposinf(expected[mask]))
                    finite=mask&np.isfinite(expected)
                    distance=np.abs(buffer.view('u2')[finite].astype('i4')-expected.view('u2')[finite].astype('i4'))
                    self.assertLessEqual(int(distance.max(initial=0)),1)
                    np.testing.assert_array_equal(buffer[~mask],np.float16(-2.))


if __name__=='__main__':unittest.main()
