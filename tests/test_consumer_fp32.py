"""Column snapshots preserve typed views, effects and complete consumers."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer,Kernel,Schedule,for_loop,input_tensor,jit,load_block,store_block
from aks.assertions import after
from aks.consumer_fp32 import snapshot_base,compatible_consumers
from aks.region_operands import operand_consumers


def saved_driver(*values):
    return SimpleNamespace(materialized={n:(64+i*4096,'f32') for i,n in enumerate(values)},
        filling_materialized=set(),completed_capture_effect=lambda _:False)


class ConsumerFP32Tests(unittest.TestCase):
    def test_matrix_axis_and_snapshot_boundaries(self):
        x=input_tensor('x',(33,17)); d=saved_driver(x)
        self.assertEqual(snapshot_base(d,x,1),64)
        self.assertEqual(snapshot_base(d,x.T,0),64)
        self.assertEqual(snapshot_base(d,x.T.T,1),64)
        for value,axis in ((x,0),(x.T,1),(x.cast('bf16'),1),(x.reshape(17,33),1)):
            self.assertIsNone(snapshot_base(d,value,axis))
        view=x.T;d.materialized[view]=(8192,'f32')
        self.assertEqual(snapshot_base(d,view,1),8192)
        self.assertIsNone(snapshot_base(d,view,0))
        d.filling_materialized.add(x)
        self.assertIsNone(snapshot_base(d,x,1))

    def test_unfinished_effect_and_public_inputs(self):
        x=input_tensor('x',(33,17));token=input_tensor('token',(),'i32')
        d=saved_driver(x);value=after(token,x.T)
        self.assertIsNone(snapshot_base(d,value,0))
        d.completed_capture_effect=lambda _:True
        self.assertEqual(snapshot_base(d,value,0),64)
        self.assertIsNone(snapshot_base(saved_driver(),x,1))

    def test_closed_consumers_and_escaping_values(self):
        p=input_tensor('x',(33,17)).exp()
        total=p.sum(0,keepdims=True,order='ordered')
        products=(input_tensor('w',(19,33))@p,p.T@input_tensor('v',(33,19)))
        for product in products:
            for escaped in (False,True):
                graph=Kernel('closed',(total,product,p) if escaped else (total,product))
                d=SimpleNamespace(packing_consumers=operand_consumers(graph.nodes),resident_matrices={},
                    packing_outputs=set(graph.outputs),packing_once=set(),completed_capture_effect=lambda _:False)
                self.assertEqual(compatible_consumers(d,(total,),p),not escaped)
        wrong=p@input_tensor('bad',(17,19))
        graph=Kernel('wrong',(total,wrong));d.packing_consumers=operand_consumers(graph.nodes)
        d.packing_outputs=set(graph.outputs)
        self.assertFalse(compatible_consumers(d,(total,),p))


def changed_public(a:Buffer,b:Buffer,out:Buffer,count):
    for i in range(count):
        left=load_block(a,(0,0),(63,33)).T
        right=load_block(b,(0,0),(63,35))
        store_block(a,(0,0),0,block_shape=a.shape)
        store_block(b,(0,0),0,block_shape=b.shape)
        store_block(out,(0,0),left@right+left.sum(1,keepdims=True))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class NativeConsumerFP32Tests(unittest.TestCase):
    def test_transposed_snapshots_survive_public_writes(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'fp32-snapshots')
        rng=np.random.default_rng(3116)
        aa=rng.normal(0,.2,(63,33)).astype('f4');bb=rng.normal(0,.2,(63,35)).astype('f4')
        for backend in ('c','llvm'):
            a,b=guarded_copy(aa),guarded_copy(bb);out=guarded_empty((33,35),'f4');count=np.array(1,'i4')
            with jit(changed_public,compiler=compiler,backend=backend) as entry:
                compiled=entry.compile(a.array,b.array,out.array,count)
                ws=guarded_empty((compiled.workspace_bytes,),'u1')
                with compiled.prepare(a.array,b.array,out.array,count,workspace=ws.array) as call:
                    for trips in (-1,0,1,2):
                        for sign in (1,-1):
                            a.array[...]=sign*aa;b.array[...]=bb;out.array.fill(-17);count[...]=trips
                            call()
                            left=(sign*aa).astype('f8').T
                            expected=(left@bb.astype('f8')+left.sum(1,keepdims=True) if trips==1 else
                                      np.full((33,35),-17 if trips<1 else 0))
                            np.testing.assert_allclose(out.array,expected,rtol=3e-5,atol=3e-6)
                            for guard in (a,b,out,ws):guard.check()

    def test_ordered_multi_reduction_and_irregular_tails(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        from aks import consumer_fp32
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'fp32-reductions')
        rng=np.random.default_rng(3117)
        x,w=input_tensor('x',(33,17)),input_tensor('w',(33,33));count=input_tensor('count',(),'i32')
        def body(i,state,w):
            p=(state*.01).exp()
            return w@p*.1+p.sum(0,keepdims=True,order='ordered')*.001+p.max(0,keepdims=True)*.01
        graph=Kernel('column_multi_reduction',for_loop(count,x,body,captures=(w,)))
        schedule=Schedule(matrix_engine='sme',workspace_reuse=True,state_rotation=True)
        for backend in ('c','llvm'):
            with patch.object(consumer_fp32,'lower_column_snapshot',return_value=None):
                baseline=compiler.build(graph,backend=backend,schedule=schedule)
            candidate=compiler.build(graph,backend=backend,schedule=schedule)
            for trips in (0,1,3):
                data=dict(x=rng.normal(0,.2,x.shape).astype('f4'),w=rng.normal(0,.02,w.shape).astype('f4'),count=np.array(trips,'i4'))
                outputs=[exe(**data)[0] for exe in (baseline,candidate)]
                np.testing.assert_array_equal(outputs[0].view('u4'),outputs[1].view('u4'))
                np.testing.assert_allclose(outputs[1],graph.interpret(**data)[0],rtol=3e-5,atol=3e-6)


if __name__=='__main__':unittest.main()
