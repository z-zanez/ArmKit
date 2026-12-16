import unittest
from aks import Kernel,input_tensor
from aks.inplace_views import affine_reads,safe_alias

class InplaceViewTests(unittest.TestCase):
    def test_pointwise_slice_and_cross_output_dependence(self):
        x=input_tensor('x',(8,))
        k=Kernel('split',(x[:4]+1,x[4:]*2))
        reads=affine_reads(k)
        self.assertTrue(safe_alias(k,reads,0,0,(0,(8,),(4,),4),(0,(4,),(4,),4)))
        self.assertTrue(safe_alias(k,reads,1,0,(0,(8,),(4,),4),(16,(4,),(4,),4)))
        k=Kernel('dependent',(x[:4]+1,x[:4]*2))
        self.assertFalse(safe_alias(k,affine_reads(k),0,0,(0,(8,),(4,),4),(0,(4,),(4,),4)))

    def test_shifted_read_and_transpose_reject(self):
        x=input_tensor('x',(8,))
        k=Kernel('shift',x[1:]+x[:-1])
        self.assertFalse(safe_alias(k,affine_reads(k),0,0,(0,(8,),(4,),4),(0,(7,),(4,),4)))
        x=input_tensor('x',(4,4));k=Kernel('transpose',x.transpose(1,0)+1)
        self.assertFalse(safe_alias(k,affine_reads(k),0,0,(0,(4,4),(16,4),4),(0,(4,4),(16,4),4)))

    def test_row_gaps_are_not_aliases(self):
        x=input_tensor('x',(4,8));k=Kernel('rows',(x[:,:7]+1,x[:,7:]+2))
        self.assertTrue(safe_alias(k,affine_reads(k),0,0,(0,(4,8),(32,4),4),(0,(4,7),(32,4),4)))
        self.assertTrue(safe_alias(k,affine_reads(k),1,0,(0,(4,8),(32,4),4),(28,(4,1),(32,4),4)))

    def test_reduction_and_broadcast_reject(self):
        x=input_tensor('x',(4,4));k=Kernel('sum',x.sum(0))
        self.assertIsNone(affine_reads(k))
        x=input_tensor('x',(1,));k=Kernel('broadcast',x.broadcast_to(4)+1)
        self.assertFalse(safe_alias(k,affine_reads(k),0,0,(0,(1,),(4,),4),(0,(4,),(4,),4)))

    def test_singleton_and_reverse(self):
        x=input_tensor('x',(4,));k=Kernel('singleton',x.reshape(1,4)+1)
        self.assertTrue(safe_alias(k,affine_reads(k),0,0,(0,(4,),(4,),4),(0,(1,4),(16,4),4)))
        k=Kernel('reverse',x+1)
        self.assertTrue(safe_alias(k,affine_reads(k),0,0,(12,(4,),(-4,),4),(12,(4,),(-4,),4)))

if __name__=='__main__':unittest.main()
