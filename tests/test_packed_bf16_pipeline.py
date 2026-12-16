import unittest
from aks import Kernel, Schedule, Target, input_tensor
from aks.packed_pairs_product import lower


class PackedPipelineTests(unittest.TestCase):
    def setUp(self):
        self.target = Target('aarch64-linux-gnu', features=('sve','sve2','sme','sme-b16f32'),
                             sve_bits=512, sme_bits=512)
        self.schedule = Schedule(matrix_engine='sme',tile=(16,64,32),bf16_mode='sme-standard')
        pairs = 13
        a = input_tensor('a',(pairs,32),'bf16')
        b = input_tensor('b',(pairs,128),'bf16')
        left = a.reshape(pairs,16,2).transpose(1,0,2).reshape(16,2*pairs)
        right = b.reshape(pairs,64,2).transpose(0,2,1).reshape(2*pairs,64)
        self.graph = Kernel('product',left @ right)

    def test_policy_and_guarded_access(self):
        program = lower(self.graph,self.schedule,self.target)
        def walk(block):
            for ins in block:
                yield ins
                yield from walk(ins.body)
        ops = list(walk(program.body))
        pipelines = [ins for ins in ops if ins.op=='arm_bf16_pair_pipeline']
        self.assertEqual([(ins.attrs['pairs'],ins.attrs['tiles']) for ins in pipelines],[(13,4)])
        self.assertTrue(any(ins.op=='arm_source_halfs' for ins in ops))
        self.assertTrue(any(ins.op=='arm_mopa_bf16' for ins in ops))
        self.assertIsNone(lower(self.graph,Schedule(matrix_engine='sve',tile=(1,32,1)),self.target))
        self.assertIsNone(lower(self.graph,Schedule(),self.target))
