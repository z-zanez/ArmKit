import os,unittest
from pathlib import Path
from types import SimpleNamespace
from fractions import Fraction
from unittest.mock import patch
import numpy as np
from aks import CpuTopology,ExecutionResources,FunctionBundle,TensorType,jit,bfloat16_dtype
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.testing import guarded_copy,guarded_empty
from aks.logical_half_selection import execution_score,select
from aks import Buffer,Tile,load_block,store_block,program_id,constant_table
from test_compact_right import projection as right,launch as right_launch

def left(x:Buffer,b:Buffer,out:Buffer,rows=Tile('out',1),precision='f16'):
    head,first=program_id(1),program_id(0)*rows
    k,n=x.shape[2],b.shape[2]
    value=load_block(x,(head,first,0),(1,rows,k)).reshape(rows,k)
    weight=load_block(b,(head,0,0),(1,k,n)).reshape(k,n)
    p=(value*.01).exp()
    total=p.sum(1,keepdims=True)
    result=p.cast(precision)@weight+total*.001
    store_block(out,(head,first,0),result.reshape(1,rows,n))

def left_launch(meta):
    return ((meta['out'].shape[1]+meta['rows']-1)//meta['rows'],meta['out'].shape[0])

def blocked(x:Buffer,b:Buffer,out:Buffer,rows=Tile('out',1),
            reduction=Tile('x',2,'reduction'),precision='f16'):
    head,first=program_id(1),program_id(0)*rows
    n=b.shape[2]
    result=constant_table((0.,)).broadcast_to((rows,n))
    for block in range((x.extent(2)+reduction-1)//reduction):
        value=load_block(x,(head,first,block*reduction),(1,rows,reduction)).reshape(rows,reduction)
        weight=load_block(b,(head,block*reduction,0),(1,reduction,n)).reshape(reduction,n)
        result=result+value.cast(precision)@weight
    store_block(out,(head,first,0),result.reshape(1,rows,n))

FUNCTIONS={'left':(left,left_launch),'right':(right,right_launch),'blocked':(blocked,left_launch)}

def reference(kind,a,b,half):
    if kind=='blocked':
        return a.astype(half).astype('f8')@b.astype('f8')
    p=np.exp(a.astype('f8')*.01)
    if kind=='right':
        return b.astype('f8')@p.astype(half).astype('f8').swapaxes(-1,-2)+p.sum(-1)[:,None,:]*.001
    return p.astype(half).astype('f8')@b.astype('f8')+p.sum(-1,keepdims=True)*.001

class CostTests(unittest.TestCase):
    def plan(self,work=100,tasks=8,workspace=64):
        return dict(compute_tasks=tasks,workers=4,active_worker_workspace_bytes=workspace,
            lowered_work=dict(operations={'arm_mopa_f16':dict(lower=10,upper=10),
                'arm_fexpa':dict(lower=work,upper=work),'add':dict(lower=0,upper=None)}))
    def test_unknown_work_and_active_workers(self):
        self.assertEqual(execution_score(self.plan()),(Fraction(110,4),Fraction(10,4)))
        self.assertEqual(execution_score(self.plan(tasks=5)),execution_score(self.plan()))
        self.assertEqual(execution_score(self.plan(tasks=2)),(Fraction(110,2),Fraction(10,2)))
        self.assertIsNone(execution_score(self.plan(tasks=0)))
        plan=self.plan();plan['lowered_work']['operations']['arm_fexpa']['upper']=None
        self.assertIsNone(execution_score(plan))
        plan=self.plan();del plan['lowered_work']['operations']['arm_mopa_f16']
        self.assertIsNone(execution_score(plan))
    def test_bounded_candidates_actual_cost_and_cache(self):
        fn=SimpleNamespace(resources=SimpleNamespace(cache_bytes=256))
        records=[(Fraction(i+1),(i+1,),dict(rows=i+1),i,(8,),('graph',None)) for i in range(8)]
        calls=[]
        def inspect(fn,args,grid,**kw):
            calls.append(args)
            return self.plan(work={0:500,1:200,2:100,3:50,7:300}[args],workspace=256 if args==3 else 128 if args==7 else 64)
        with patch('aks.logical_tile_plans._inspect_execution',side_effect=inspect):
            self.assertEqual(select(fn,records,records[-1]),(dict(rows=3),True))
        self.assertEqual(calls,[0,1,2,3,7])
        with patch('aks.logical_tile_plans._inspect_execution',side_effect=ValueError('unsupported')):
            self.assertEqual(select(fn,records,records[-1]),(None,False))

    def test_vector_savings_cannot_hide_more_matrix_work(self):
        fn=SimpleNamespace(resources=SimpleNamespace(cache_bytes=256))
        records=[(Fraction(i+1),(i+1,),dict(rows=i+1),i,(8,),None) for i in range(2)]
        def inspect(fn,args,grid,**kw):
            plan=self.plan(work=20 if args==0 else 100)
            if args==0:
                plan['lowered_work']['operations']['arm_mopa_f16']=dict(lower=20,upper=20)
            return plan
        with patch('aks.logical_tile_plans._inspect_execution',side_effect=inspect):
            self.assertEqual(select(fn,records,records[-1]),(dict(rows=2),True))

    def test_overlapping_work_bounds_keep_anchor(self):
        fn=SimpleNamespace(resources=SimpleNamespace(cache_bytes=256))
        records=[(Fraction(i+1),(i+1,),dict(rows=i+1),i,(8,),None) for i in range(2)]
        def inspect(fn,args,grid,**kw):
            plan=self.plan(work=99 if args==0 else 100)
            plan['lowered_work']['operations']['arm_fexpa']['lower']=50
            return plan
        with patch('aks.logical_tile_plans._inspect_execution',side_effect=inspect):
            self.assertEqual(select(fn,records,records[-1]),(dict(rows=2),True))
        self.assertEqual(execution_score(inspect(fn,0,None),upper=False),
                         (Fraction(60,4),Fraction(10,4)))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeTests(unittest.TestCase):
    def test_warm_binding_explicit_override_and_export(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'half-logical';compiler=Compiler(cache_dir=root/'safety')
        rng=np.random.default_rng(26110824)
        cpus=CpuTopology.host().select(2,policy='single-numa')
        with NativePool(2,cpus=cpus,compiler=compiler) as pool:
            for kind in ('left','right','blocked'):
                for backend in ('c','llvm'):
                    for dtype in ('f16','bf16'):
                        half='f2' if dtype=='f16' else bfloat16_dtype()
                        shapes=(((2,97,65),(2,19,65),(2,19,97)) if kind=='right' else
                                ((2,97,65),(2,65,19),(2,97,19)))
                        x=guarded_copy(rng.normal(0,.1,shapes[0]).astype('f4'))
                        b=guarded_copy(rng.normal(0,.1,shapes[1]).astype(half))
                        out=guarded_empty(shapes[2],'f4');arrays=(x.array,b.array,out.array)
                        function,grid=FUNCTIONS[kind]
                        with jit(function,compiler=compiler,pool=pool,backend=backend,
                                 resources=ExecutionResources(pool.target,2,768<<10)) as fn:
                            entry=fn[grid];exe=entry.compile(*arrays,precision=dtype)
                            self.assertTrue(fn._logical_choices)
                            with patch('aks.logical_tile_selection._search',side_effect=AssertionError('warm replan')):
                                with entry.prepare(*arrays,precision=dtype) as call:
                                    for _ in range(2):
                                        call()
                                        np.testing.assert_allclose(out.array,reference(kind,x.array,b.array,half),rtol=.005,atol=5e-4)
                                        x.array[:]*=-.5
                                with exe.prepare(*arrays,precision=dtype) as call:
                                    call();expected=out.array.copy()
                                fixed=dict(rows=17,precision=dtype)
                                if kind=='blocked':fixed['reduction']=29
                                schema=entry._bind_for_grid(arrays,fixed)[2]
                                self.assertEqual(dict(schema)['rows'],('int',17))
                                if kind=='blocked':self.assertEqual(dict(schema)['reduction'],('int',29))
                            path=exe.export(root/f'export-{kind}-{backend}-{dtype}')
                            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('deployment compiled')):
                                with FunctionBundle(path).load(pool=pool) as replay:
                                    replay(*arrays,precision=dtype)
                            np.testing.assert_array_equal(out.array.view('u4'),expected.view('u4'))
                        for allocation in (x,b,out):allocation.check()
                        print('SAFETY_PASS',kind,backend,dtype,dict(exe.logical_tiles),flush=True)
if __name__=='__main__':unittest.main()
