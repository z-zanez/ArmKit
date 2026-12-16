"""Scoped reuse of compatible low-precision right operand layouts."""
import os,unittest
from contextlib import contextmanager,nullcontext,ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from aks import (Buffer,Tile,Kernel,Schedule,TensorType,ExecutionResources,cond,for_loop,input_tensor,
                 jit,load_block,store_block,constant_table,program_id,bfloat16_dtype)
from aks.assertions import after
from aks.packed_right_reuse import advance,select,value_key
from aks.grid_context import grid_scope
from test_auto_schedule import TARGET,offline_compiler
@contextmanager
def disabled():
    with patch('aks.packed_right_reuse.select',lambda *args:(None,{})):
        yield

def fanout(a:Buffer,b:Buffer,c:Buffer,output:Buffer,
           rows=Tile('a',1),reduction=Tile('a',2,'reduction'),dtype='bf16',share_left=True):
    head,first=program_id(1),program_id(0)*rows
    columns=b.shape[2]
    u=constant_table((0.,)).broadcast_to((rows,columns))
    v=constant_table((0.,)).broadcast_to((rows,columns))
    for block in range((a.extent(2)+reduction-1)//reduction):
        left=load_block(a,(head,first,block*reduction),(1,rows,reduction)).reshape(rows,reduction)
        right=load_block(b,(head,block*reduction,0),(1,reduction,columns)).reshape(reduction,columns)
        left=(left*.5).cast(dtype,rounding='trunc' if dtype=='i8' else None,saturate=True if dtype=='i8' else None)
        right=(right*.5).cast(dtype,rounding='trunc' if dtype=='i8' else None,saturate=True if dtype=='i8' else None)
        if share_left:
            other=load_block(c,(head,block*reduction,0),(1,reduction,columns)).reshape(reduction,columns)
            other=(other*.5).cast(dtype,rounding='trunc' if dtype=='i8' else None,saturate=True if dtype=='i8' else None)
            u=u+(left@right).cast('f32')
            v=v+(left@other).cast('f32')
        else:
            other=load_block(c,(head,first,block*reduction),(1,rows,reduction)).reshape(rows,reduction)
            other=(other*.5).cast(dtype,rounding='trunc' if dtype=='i8' else None,saturate=True if dtype=='i8' else None)
            u=u+(left@right).cast('f32')
            v=v+(other@right).cast('f32')
    store_block(output,(head,first,0),(u+v).reshape(1,rows,columns))
def launch(meta):
    return ((meta['a'].shape[1]+meta['rows']-1)//meta['rows'],meta['a'].shape[0])

class PackedRightTests(unittest.TestCase):
    def setup_values(self,dtype='f16'):
        a=input_tensor('a',(17,19),dtype);b=input_tensor('b',(19,13),dtype)
        driver=SimpleNamespace(retained_packed_right={},packed_read_operands={},packing_once=(),
            completed_capture_effect=lambda _:True,block_plan=SimpleNamespace(policy=SimpleNamespace(reuse='auto')))
        child=SimpleNamespace(panel_width=0,lanes=16,groups=10,group_width=2,
            schedule=Schedule(matrix_engine='sme',tile=(16,64,32)))
        return driver,a,b,child
    def test_completed_identity_and_layout_changes(self):
        driver,a,b,child=self.setup_values()
        key,cache=select(driver,a@b,child);cache[key]=128
        wrapped=after(input_tensor('token',(),'i32'),b)
        advance(driver,a@wrapped)
        next_key,cache=select(driver,a@wrapped,child)
        self.assertEqual(next_key,key);self.assertEqual(cache[next_key],128)
        child.schedule=replace(child.schedule,tile=(32,32,32))
        next_key,cache=select(driver,a@b,child)
        self.assertNotEqual(next_key,key);self.assertFalse(cache)
        cache[next_key]=128
        driver.completed_capture_effect=lambda _:False
        advance(driver,a@wrapped)
        self.assertFalse(driver.retained_packed_right)
    def test_policy_invariants_and_batches_do_not_reuse(self):
        for reason in ('policy','invariant','snapshot','panel','direct','batch','fp32'):
            driver,a,b,child=self.setup_values()
            key,cache=select(driver,a@b,child);cache[key]=128
            product=a@b
            if reason=='policy':driver.block_plan.policy.reuse='none'
            if reason=='invariant':driver.packing_once=(b,)
            if reason=='snapshot':driver.packed_read_operands[b]=256
            if reason=='panel':child.panel_width=64
            if reason=='direct':child.schedule=replace(child.schedule,direct_rhs=True)
            if reason=='batch':product=input_tensor('batch',(2,17,19),'f16')@b
            if reason=='fp32':
                advance(driver,a.cast('f32')@b.cast('f32'))
                self.assertFalse(cache);continue
            next_key,new_cache=select(driver,product,child)
            self.assertIsNone(next_key);self.assertFalse(new_cache);self.assertFalse(cache)
    def test_source_layout_reuse_only_on_shared_right(self):
        for backend in ('c','llvm'):
            for dtype in ('f16','bf16','i8'):
                for share_left in (False,True):
                    shapes=((2,97,129),(2,129,48),(2,129,48) if share_left else (2,97,129),(2,97,48))
                    args=tuple(TensorType(s) for s in shapes)
                    reused=[]
                    def tracked(driver,product,child):
                        key,cache=select(driver,product,child)
                        reused.append(key in cache)
                        return key,cache
                    with patch('aks.packed_right_reuse.select',tracked):
                        comp=offline_compiler()
                        with jit(fanout,compiler=comp,resources=ExecutionResources(TARGET,2,768<<10)) as fn:
                            bound,_,schema=fn._bind_artifact(args,dict(rows=32,reduction=64,dtype=dtype,share_left=share_left))
                            with grid_scope(fn[launch]._resolve(schema)):graph,_=fn._trace_bound(bound)
                            comp._source(graph,backend,Schedule(matrix_engine='sme',tile=(16,64,32),
                                bf16_mode='sme-standard' if dtype=='bf16' else 'strict'),TARGET)
                    self.assertEqual(any(reused),not share_left,(backend,dtype,share_left,reused))

from aks.runtime import Compiler
from aks.testing import guarded_copy,guarded_empty
def quantize(value,dtype):
    return value.cast(dtype,rounding='trunc' if dtype=='i8' else None,saturate=True if dtype=='i8' else None)
def graph(dtype,branch):
    x=input_tensor('x',(17,19));b=input_tensor('b',(19,19));c=input_tensor('c',(17,19))
    count=input_tensor('count',(),'i32')
    def products(x,b,c):
        left=quantize(x*.5,dtype);right=quantize(b*.5,dtype);other=quantize(c*.5,dtype)
        return ((left@right).cast('f32')+(other@right).cast('f32'))*.125
    if branch:
        result=cond(count>0,products,lambda x,b,c:products(x,b,c*-.5),captures=(x,b,c))+products(x,b,c)
    else:
        def body(i,state,b,c):return products(state+i.cast('f32')*.125,b,c)
        result=for_loop(count,x,body,captures=(b,c))
    return Kernel('packed_lifecycle',result)
def snapshots(a:Buffer,b:Buffer,c:Buffer,out:Buffer,dtype='bf16'):
    left=load_block(a,(0,0),(17,19)).cast(dtype,rounding='trunc' if dtype=='i8' else None,saturate=True if dtype=='i8' else None)
    right=load_block(b,(0,0),(19,13))
    other=load_block(c,(0,0),(17,19)).cast(dtype,rounding='trunc' if dtype=='i8' else None,saturate=True if dtype=='i8' else None)
    saved=(right*.5).cast(dtype,rounding='trunc' if dtype=='i8' else None,saturate=True if dtype=='i8' else None)
    first=(left@saved).cast('f32')
    store_block(b,(0,0),right+1.)
    second=(other@saved).cast('f32')
    fresh=(load_block(b,(0,0),(19,13))*.5).cast(dtype,rounding='trunc' if dtype=='i8' else None,saturate=True if dtype=='i8' else None)
    third=(left@fresh).cast('f32')
    store_block(out,(0,0),first+second+third)
@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativePackedRightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global ROOT
        ROOT=Path(os.environ['AKS_TEST_ARTIFACTS'])/'packed-right-reuse'
        ROOT.mkdir(parents=True,exist_ok=True)
    def test_loops_branches_and_special_values(self):
        rng=np.random.default_rng(26110802);bfloat16_dtype()
        for backend in ('c','llvm'):
            for dtype in ('f16','bf16','i8'):
                for branch in (False,True):
                    kernel=graph(dtype,branch);executables=[]
                    with ExitStack() as stack:
                        for active in (False,True):
                            comp=Compiler(cache_dir=ROOT/f'{backend}-{dtype}-{branch}-{active}')
                            with nullcontext() if active else disabled():
                                executable=comp.build(kernel,backend=backend,schedule=Schedule(
                                    matrix_engine='sme',tile=(16,64,32),workspace_reuse=True,state_rotation=True,
                                    bf16_mode='sme-standard' if dtype=='bf16' else 'strict')).native(comp)
                            executables.append(executable)
                        inputs=[guarded_copy(rng.normal(0,.1,s).astype('f4')) for s in ((17,19),(19,19),(17,19))]
                        if dtype=='i8':
                            for value in inputs:value.array[:]=rng.integers(-8,9,value.array.shape)
                        count=guarded_copy(np.array(0,'i4'));outputs=[guarded_empty((17,19),'f4') for _ in executables]
                        work=[guarded_empty(e.workspace_bytes,'u1') for e in executables]
                        binding=dict(zip(('x','b','c'),(v.array for v in inputs)));binding['count']=count.array
                        calls=[e.prepare(**binding,outputs=(o.array,),workspace=w.array)
                               for e,o,w in zip(executables,outputs,work)]
                        for trips in (-1,0,1,3):
                            count.array[...]=trips
                            inputs[0].array[:]*=-.5
                            for call in calls:call()
                            np.testing.assert_array_equal(outputs[0].array.view('u4'),outputs[1].array.view('u4'))
                            np.testing.assert_allclose(outputs[1].array,kernel.interpret(**binding)[0],rtol=4e-4,atol=4e-5)
                            for guard in (*inputs,count,*outputs,*work):guard.check()
                        if dtype!='i8':
                            inputs[0].array.flat[0]=np.inf;inputs[1].array.flat[0]=0.
                            for call in calls:call()
                            np.testing.assert_array_equal(outputs[0].array.view('u4'),outputs[1].array.view('u4'))
                    print('PACKED_LIFECYCLE',backend,dtype,branch,flush=True)
    def test_snapshot_before_write_and_fresh_read(self):
        rng=np.random.default_rng(26110803)
        for backend in ('c','llvm'):
            for dtype in ('f16','bf16','i8'):
                original=[rng.integers(-6,7,s).astype('f4') for s in ((17,19),(19,13),(17,19))]
                results=[]
                with ExitStack() as stack:
                    for active in (False,True):
                        comp=Compiler(cache_dir=ROOT/f'snapshot-{backend}-{dtype}-{active}')
                        fn=stack.enter_context(jit(snapshots,compiler=comp,backend=backend))
                        guards=[guarded_copy(a) for a in original]+[guarded_empty((17,13),'f4')]
                        arrays=tuple(v.array for v in guards)
                        with nullcontext() if active else disabled():
                            exe=fn.compile(*arrays,dtype=dtype)
                        with exe.prepare(*arrays,dtype=dtype) as call:call()
                        np.testing.assert_array_equal(arrays[1],original[1]+1)
                        for i in (0,2):np.testing.assert_array_equal(arrays[i],original[i])
                        for guard in guards:guard.check()
                        results.append(arrays[-1].copy())
                np.testing.assert_array_equal(results[0].view('u4'),results[1].view('u4'))
                print('PACKED_SNAPSHOT',backend,dtype,flush=True)
