"""Large FP32 exp sums share a closed matrix snapshot without a cache cap."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from aks import Kernel, Schedule, for_loop, input_tensor
from aks import consumer_fp32 as cf
from aks.region_operands import operand_consumers

class UncachedFP32Tests(unittest.TestCase):
    def fixture(self, shape=(65,257), order='reassociated', escaped=False):
        p=input_tensor('x',shape).exp()
        total=p.sum(0,keepdims=True,order=order)
        product=p.T@input_tensor('w',(shape[0],19))
        graph=Kernel('closed_large',(total,product,p) if escaped else (total,product))
        d=SimpleNamespace(region_vectorize=True,materialized={},resident_matrices={},
            packing_consumers=operand_consumers(graph.nodes),packing_outputs=set(graph.outputs),
            packing_once=set(),completed_capture_effect=lambda _:False)
        return d,p,total

    def test_size_limit_only_relaxed_for_closed_users(self):
        d,p,total=self.fixture()
        self.assertFalse(cf.compatible_consumers(d,(total,),p))
        self.assertTrue(cf.compatible_consumers(d,(total,),p,element_limit=None))
        d,p,total=self.fixture(escaped=True)
        self.assertFalse(cf.compatible_consumers(d,(total,),p,element_limit=None))

    def test_ordered_existing_once_and_small_paths_are_unchanged(self):
        d,p,total=self.fixture(order='ordered')
        self.assertIsNone(cf.lower_column_snapshot(d,(total,),()))
        d,p,total=self.fixture((33,17))
        self.assertIsNone(cf.lower_column_snapshot(d,(total,),()))
        d,p,total=self.fixture()
        for once in ((p,),(total,)):
            self.assertIsNone(cf.lower_column_snapshot(d,(total,),(),once=once))
        d.materialized[p]=(0,'f32')
        self.assertIsNone(cf.lower_column_snapshot(d,(total,),()))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm worker required')
class NativeUncachedFP32Tests(unittest.TestCase):
    def test_loop_tails_fresh_inputs_and_special_values(self):
        import numpy as np
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        from aks.vector_phases import walk
        rng=np.random.default_rng(110204)
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'large-fp32-cache')
        for backend in ('c','llvm'):
            for rows,width,product_first in ((65,257,False),(64,320,False),(65,257,True)):
                with self.subTest(backend=backend,shape=(rows,width),product_first=product_first):
                    x=input_tensor('x',(rows,width));w=input_tensor('w',(rows,rows))
                    count=input_tensor('count',(),'i32')
                    def body(i,state,weight):
                        p=(state*.01).exp()
                        total=p.sum(0,keepdims=True,order='reassociated')
                        product=weight@p*.01
                        return product+total*.001 if product_first else total*.001+product
                    graph=Kernel('large_fp32_recurrence',for_loop(count,x,body,captures=(w,)))
                    schedule=Schedule(matrix_engine='sme',tile=(16,64,32),workspace_reuse=True,state_rotation=True)
                    with patch.object(cf,'lower_column_snapshot',return_value=None):
                        baseline=compiler.build(graph,backend=backend,schedule=schedule)
                    selected=[]
                    original=cf.lower_column_snapshot
                    def record(driver,group,cached,**kwargs):
                        body=original(driver,group,cached,**kwargs)
                        if body and any(i.attrs.get('uncached_fp32_consumer') for i in walk(body)):
                            selected.append(group[0].args[0].shape)
                        return body
                    with patch.object(cf,'lower_column_snapshot',side_effect=record):
                        candidate=compiler.build(graph,backend=backend,schedule=schedule)
                    self.assertTrue(selected)
                    data=dict(x=guarded_copy(np.zeros(x.shape,'f4')),w=guarded_copy(np.zeros(w.shape,'f4')),
                              count=guarded_copy(np.array(1,'i4')))
                    executables=(baseline,candidate)
                    outputs=[guarded_empty(x.shape,'f4') for _ in executables]
                    workspaces=[guarded_empty((e.workspace_bytes,),'u1') for e in executables]
                    calls=[e.prepare(**{k:v.array for k,v in data.items()},outputs=(out.array,),workspace=ws.array)
                           for e,out,ws in zip(executables,outputs,workspaces)]
                    for trips,special in ((0,False),(1,False),(2,False),(1,True)):
                        data['count'].array[...]=trips
                        data['x'].array[...]=rng.normal(0,.3,x.shape)
                        data['w'].array[...]=rng.normal(0,.01,w.shape)
                        if special:data['x'].array.flat[:6]=[np.nan,np.inf,-np.inf,0,-0.,1e-38]
                        for call in calls:call()
                        old,new=[v.array for v in outputs]
                        np.testing.assert_array_equal(np.isnan(old),np.isnan(new))
                        np.testing.assert_array_equal(np.isposinf(old),np.isposinf(new))
                        np.testing.assert_array_equal(np.isneginf(old),np.isneginf(new))
                        finite=np.isfinite(old)
                        np.testing.assert_allclose(new[finite],old[finite],rtol=3e-5,atol=3e-6)
                        if not special:
                            ref=data['x'].array.astype('f8')
                            weight=data['w'].array.astype('f8')
                            for _ in range(trips):
                                p=np.exp(ref*.01)
                                ref=weight@p*.01+p.sum(0,keepdims=True)*.001
                            np.testing.assert_allclose(new,ref,rtol=3e-5,atol=3e-6)
                        for guard in (*data.values(),*outputs,*workspaces):guard.check()
                    print('UNCACHED_FP32_PASS',backend,rows,width,product_first,flush=True)

if __name__=='__main__':unittest.main()
