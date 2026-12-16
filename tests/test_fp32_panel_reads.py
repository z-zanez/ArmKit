import unittest
from aks import Kernel,arange,input_tensor
from aks.ir import as_tensor
from aks.source_memory import buffer_input,memory_operation
from aks.assertions import after
from aks.fp32_panel_reads import plan as choices


def read_tensor(shape=(64,64)):
    buffer=buffer_input('weight',shape,'f32')
    read=memory_operation(as_tensor(0,'i32'),buffer,
        arange(shape[0]*shape[1]).reshape(*shape),operation='read',mask=True)
    return read


class ProofTests(unittest.TestCase):
    def test_repeated_rhs_and_shared_batches(self):
        read=read_tensor()
        for shape in ((32,64),(4,32,64)):
            a=input_tensor('a',shape)
            graph=Kernel('right',(a@read,a@read))
            self.assertEqual(set(choices(graph.nodes,graph.outputs,(32,32,32))),{read})

    def test_shared_other_views_and_escaping_decline(self):
        read=read_tensor();a=input_tensor('a',(32,64))
        for outputs in ((a@read,read),(a@read,a@read.T),(a@read,read.sum(0)),
                        (a@(read+1),),(input_tensor('short',(32,32))@read[:32],)):
            graph=Kernel('fallback',outputs)
            self.assertFalse(choices(graph.nodes,graph.outputs,(32,32,32)))

    def test_unit_views_and_unknown_effect(self):
        read=read_tensor();a=input_tensor('a',(32,64))
        value=after(as_tensor(0,'i32'),read).reshape(1,64,64).reshape(64,64)
        graph=Kernel('unit',a@value)
        self.assertEqual(set(choices(graph.nodes,graph.outputs,(32,32,32))),{read})
        graph=Kernel('effect',a@after(input_tensor('token',(),'i32'),read))
        self.assertFalse(choices(graph.nodes,graph.outputs,(32,32,32)))

    def test_short_reductions_and_small_domains_decline(self):
        for m,k,n in ((31,64,64),(32,63,64),(32,64,32)):
            read=read_tensor((k,n));a=input_tensor('a',(m,k));graph=Kernel('tail',a@read)
            self.assertFalse(choices(graph.nodes,graph.outputs,(32,32,32)))

    def test_compact_tail_selection(self):
        for n in (33,47,63,65,79,95,97):
            read=read_tensor((64,n));a=input_tensor('a',(32,64))
            graph=Kernel('compact_tail',a@read)
            self.assertEqual(set(choices(graph.nodes,graph.outputs,(32,32,32))),{read})
            escaping=Kernel('escaping_tail',(a@read,read))
            self.assertFalse(choices(escaping.nodes,escaping.outputs,(32,32,32)))

    def test_compact_panel_mapping_is_bijective_and_vector_contiguous(self):
        from aks.fp32_panel_reads import panel_offset
        class Evaluate:
            def const(self,body,value):return value
            def emit(self,body,op,dtype,*args):
                if op=='idiv':return args[0]//args[1]
                if op=='rem':return args[0]%args[1]
                if op=='eq':return args[0]==args[1]
                if op=='select':return args[1] if args[0] else args[2]
                raise AssertionError(op)
            def binary(self,body,op,left,right):
                if op=='mul':return left*right
                if op=='add':return left+right
                raise AssertionError(op)
        evaluator=Evaluate()
        for lanes in (4,8,16):
            width=2*lanes
            for k in (1,7,64):
                for n in (width+1,2*width-1,2*width,2*width+1,3*width-1):
                    addresses={}
                    for r in range(k):
                        for c in range(n):
                            address=panel_offset(evaluator,[],11,k,width,r,c,columns=n)
                            expected=(c//width)*k*width+r*min(width,n-(c//width)*width)+c%width+11
                            self.assertEqual(address,expected)
                            self.assertNotIn(address,addresses)
                            addresses[address]=(r,c)
                        for start in range(0,n,lanes):
                            chunk=[panel_offset(evaluator,[],11,k,width,r,c,columns=n)
                                   for c in range(start,min(start+lanes,n))]
                            self.assertEqual(chunk,list(range(chunk[0],chunk[0]+len(chunk))))
                    self.assertEqual(set(addresses),set(range(11,11+k*n)))
