"""Explicit FP32-to-FP16 casts use checked vector writes."""
import os
import unittest
import numpy as np
from aks import arange, input_tensor, kernel, store
from aks.atomic_memory import _walk
from aks.source_memory import buffer_input
from test_sve_reference_half import program, NativeHalfExecution


@kernel
def cast_write(buffer, origin, values, mask, stride=1, dtype='f16', nonlinear=False):
    result = (values*.01).exp() if nonlinear else values*.125+.5
    return store(buffer, origin+arange(values.shape[-1])*stride,result.cast(dtype),mask=mask)


def graph(width=37, dtype='f16', stride=1, transpose=False, nonlinear=False):
    output = buffer_input('buffer',(3,44),dtype)
    return cast_write.trace(output.T if transpose else output,
        input_tensor('origin',(),'i32'),input_tensor('values',(width,)),
        input_tensor('mask',(width,),'bool'),stride,dtype,nonlinear)


class F16CastStoreTests(unittest.TestCase):
    def test_half_value_casts_gain_vector_stores_with_fp16_guard(self):
        for dtype in ('f16','bf16'):
            instructions = tuple(_walk(program(graph(dtype=dtype)).body))
            self.assertTrue(any(i.op=='reference_vector_write' for i in instructions))
            self.assertEqual(any(i.op=='arm_fp16_ieee_guard' for i in instructions),dtype=='f16')


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class NativeF16CastStoreTests(unittest.TestCase):
    def test_tail_masks_views_duplicates_and_prefix_errors(self):
        bits = np.resize(np.array([0,0x80000000,0x3f808000,0x7f800001,0x7fc12345,
                                    0xff800000,0x33800000,0x007fffff],dtype='u4'),37)
        for self.backend in ('c','llvm'):
            for stride,origin,transpose in ((1,0,False),(2,3,True),(-2,90,False),
                                             (1,-3,False),(2,127,False),(0,3,False)):
                for all_active in (False,True):
                    data = dict(buffer=np.zeros((3,44),'f2'),origin=np.array(origin,'i4'),
                                values=bits.view('f4'),mask=np.ones(37,bool) if all_active else np.arange(37)%3!=0)
                    NativeHalfExecution.compare(self,graph(stride=stride,transpose=transpose),data)

    def test_finite_affine_and_exp_values(self):
        rng = np.random.default_rng(26111051)
        for self.backend in ('c','llvm'):
            for nonlinear in (False,True):
                data = dict(buffer=np.zeros((3,44),'f2'),origin=np.array(0,'i4'),
                            values=rng.normal(0,.1,37).astype('f4'),mask=np.ones(37,bool))
                NativeHalfExecution.compare(self,graph(nonlinear=nonlinear),data)


if __name__=='__main__':
    unittest.main()
