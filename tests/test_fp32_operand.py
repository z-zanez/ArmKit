from types import SimpleNamespace
import unittest
from aks import Kernel,input_tensor,for_loop
from aks.assertions import after
from aks.region_operands import operand_consumers
from aks.fp32_operand import eligible


def driver(kernel, saved):
    return SimpleNamespace(region_vectorize=True,resident_matrices={},
        materialized={n:(i*4096,'f32') for i,n in enumerate(saved)},packing_once=set(),
        region_values={},filling_materialized=set(),packing_outputs=set(kernel.outputs),
        packing_consumers=operand_consumers(kernel.nodes),completed_capture_effect=lambda _:False)


def graph(m=33,k=17,kind='affine',control='for'):
    x=input_tensor('x',(k,m));w=input_tensor('w',(k,k));b=input_tensor('bias',(m,1))
    count=input_tensor('count',(),'i32')
    def step(value,weight,bias):
        left=value.T*.25+bias
        if kind=='exp':left=left.exp()
        if kind=='tanh':left=left.tanh()
        return (left@weight).T
    if control=='for':
        output=for_loop(count,x,lambda i,v,w,b:step(v,w,b),captures=(w,b))
    elif control=='while':
        from aks import while_loop
        output,_=while_loop(lambda v,i,w,b:i>0,(x,count),
            lambda v,i,w,b:(step(v,w,b),i-1),captures=(w,b))
    else:
        from aks import cond
        output=cond(count>0,step,lambda v,w,b:v,captures=(x,w,b))
    return Kernel('physical_operand_'+kind,output)


class ProofTests(unittest.TestCase):
    def test_private_contiguous_and_shared_producers(self):
        x=input_tensor('x',(17,33));w=input_tensor('w',(17,19));bias=input_tensor('b',(33,1))
        producer=(x.T*.25+bias).exp();product=producer@w
        for outputs,expected in ((product,True),((product,producer),False),
                                 ((product,producer.sum(1)),False)):
            kernel=Kernel('proof',outputs)
            self.assertEqual(eligible(driver(kernel,(x,bias)),product),expected)
        kernel=Kernel('proof',product)
        self.assertFalse(eligible(driver(kernel,()),product))
        d=driver(kernel,(x,bias));d.filling_materialized.add(x)
        self.assertFalse(eligible(d,product))

    def test_strided_snapshot_and_pure_view_decline(self):
        x=input_tensor('x',(33,17));w=input_tensor('w',(17,19))
        product=(x*.25)@w;k=Kernel('strided',product)
        self.assertFalse(eligible(driver(k,(x,)),product))
        product=x.T@input_tensor('z',(33,19));k=Kernel('view',product)
        self.assertFalse(eligible(driver(k,(x,)),product))

    def test_completed_effect_and_unit_reshape(self):
        x=input_tensor('x',(17,33));w=input_tensor('w',(17,19));token=input_tensor('token',(),'i32')
        product=after(token,x.reshape(1,17,33).reshape(17,33).T*.5)@w
        k=Kernel('effect',product);d=driver(k,(x,))
        self.assertFalse(eligible(d,product))
        d.completed_capture_effect=lambda _:True
        self.assertTrue(eligible(d,product))

    def test_shared_snapshot_views_are_not_shared_computation(self):
        x=input_tensor('x',(17,33));w=input_tensor('w',(17,19));token=input_tensor('token',(),'i32')
        view=after(token,x.T);producer=(view*.25).exp();product=producer@w
        for escaped,expected in ((view,True),(producer,False)):
            kernel=Kernel('views',(product,escaped));d=driver(kernel,(x,))
            d.completed_capture_effect=lambda _:True
            self.assertEqual(eligible(d,product),expected)


if __name__=='__main__':unittest.main()
