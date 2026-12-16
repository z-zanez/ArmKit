"""Bounded FP32 left-layout reuse and region lifetime contracts."""
import os,unittest
from contextlib import contextmanager,nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from aks import (Buffer,ExecutionResources,Kernel,Schedule,TensorType,Tile,cond,
                 constant_table,for_loop,input_tensor,jit,load_block,program_id,store_block)
from aks.assertions import after
from aks.fp32_operand import left_cache
from aks.grid_context import grid_scope
from aks.region_sme import RegionSMELowerer
from aks.runtime import Compiler
from aks.testing import guarded_copy,guarded_empty
from test_auto_schedule import TARGET,offline_compiler

@contextmanager
def disabled():
    with patch('aks.fp32_operand.left_cache',lambda driver,operand:(operand,{})):
        yield

def projection(a:Buffer,b:Buffer,c:Buffer,output:Buffer,rows=32,reduction=64):
    head,first=program_id(1),program_id(0)*rows
    columns=b.shape[2]
    u=constant_table((0.,)).broadcast_to((rows,columns))
    v=constant_table((0.,)).broadcast_to((rows,columns))
    for block in range((a.extent(2)+reduction-1)//reduction):
        left=load_block(a,(head,first,block*reduction),(1,rows,reduction)).reshape(rows,reduction)
        right=load_block(b,(head,block*reduction,0),(1,reduction,columns)).reshape(reduction,columns)
        other=load_block(c,(head,block*reduction,0),(1,reduction,columns)).reshape(reduction,columns)
        u=u+left@right
        v=v+left@other
    store_block(output,(head,first,0),(u*v).reshape(1,rows,columns))

def launch(meta):
    return ((meta['a'].shape[1]+meta['rows']-1)//meta['rows'],meta['a'].shape[0])

class LeftReuseTests(unittest.TestCase):
    def driver(self,completed=True,reuse='auto'):
        return SimpleNamespace(retained_fp32_left={},
            completed_capture_effect=lambda _:completed,
            block_plan=SimpleNamespace(policy=SimpleNamespace(reuse=reuse)))
    def test_completed_effects_and_consecutive_values(self):
        a=input_tensor('a',(32,64));b=input_tensor('b',(32,64));token=input_tensor('token',(),'i32')
        driver=self.driver();key,cache=left_cache(driver,a);cache[key]=128
        wrapped=after(token,a)
        key,cache=left_cache(driver,wrapped)
        self.assertIs(key,a);self.assertEqual(cache[key],128)
        key,cache=left_cache(driver,b)
        self.assertIs(key,b);self.assertFalse(cache)
        key,cache=left_cache(driver,a)
        self.assertFalse(cache)
        driver.completed_capture_effect=lambda _:False
        key,cache=left_cache(driver,wrapped)
        self.assertIs(key,wrapped)
    def test_reuse_policy_and_precision_boundaries(self):
        for dtype,reuse in (('f32','none'),('f16','auto'),('bf16','auto')):
            driver=self.driver(reuse=reuse);a=input_tensor('a',(32,64),dtype)
            driver.retained_fp32_left[a]=128
            key,cache=left_cache(driver,a)
            self.assertFalse(cache);self.assertFalse(driver.retained_fp32_left)
    def test_source_loop_transposes_once_per_region(self):
        args=tuple(TensorType(s,'f32') for s in ((2,97,129),(2,129,48),(2,129,48),(2,97,48)))
        old=RegionSMELowerer.copy_to_materialized
        for backend in ('c','llvm'):
            counts=[]
            for active in (False,True):
                count=[]
                def copying(self,source,destination):
                    if destination.op=='transpose' and destination.shape==(64,32):
                        count.append(destination)
                    return old(self,source,destination)
                with nullcontext() if active else disabled():
                    with patch.object(RegionSMELowerer,'copy_to_materialized',copying):
                        compiler=offline_compiler()
                        with jit(projection,compiler=compiler,resources=ExecutionResources(TARGET,2,768<<10)) as fn:
                            bound,_,schema=fn._bind_artifact(args,{})
                            with grid_scope(fn[launch]._resolve(schema)):graph,_=fn._trace_bound(bound)
                            compiler._source(graph,backend,Schedule(matrix_engine='sme',tile=(16,64,32)),TARGET)
                counts.append(len(count))
            self.assertEqual(counts,[2,1],(backend,counts))


def state_graph():
    x=input_tensor('x',(17,19));b=input_tensor('b',(19,19));c=input_tensor('c',(19,19))
    count=input_tensor('count',(),'i32')
    def body(i,state,b,c):
        left=state+i.cast('f32')*.001
        return (left@b+left@c)*.125
    result=for_loop(count,x,body,captures=(b,c))
    return Kernel('retained_state',result)

def branch_graph():
    x=input_tensor('x',(17,19));b=input_tensor('b',(19,19));c=input_tensor('c',(19,19))
    count=input_tensor('count',(),'i32')
    y=cond(count>0,lambda a,b,c:a@b+a@c,lambda a,b,c:a@c,captures=(x,b,c))
    return Kernel('retained_branch',y+x@b)

def snapshots(a:Buffer,b:Buffer,c:Buffer,out:Buffer):
    left=load_block(a,(0,0),(17,19))
    right=load_block(b,(0,0),(19,13))
    other=load_block(c,(0,0),(19,13))
    first=left@right
    store_block(a,(0,0),left+1.)
    second=left@other
    fresh=load_block(a,(0,0),(17,19))
    third=fresh@right
    store_block(out,(0,0),first+second+third)

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeLeftReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global ROOT
        ROOT=Path(os.environ['AKS_TEST_ARTIFACTS'])/'fp32-left-reuse'
        ROOT.mkdir(parents=True,exist_ok=True)
    def test_loop_state_zero_trips_and_branches(self):
        rng=np.random.default_rng(26110791)
        for backend in ('c','llvm'):
            for factory in (state_graph,branch_graph):
                graph=factory();executables=[]
                compilers=[Compiler(cache_dir=ROOT/f'cache-{backend}-{factory.__name__}-{i}') for i in range(2)]
                for i,compiler in enumerate(compilers):
                    with nullcontext() if i else disabled():
                        executables.append(compiler.build(graph,backend=backend,
                            schedule=Schedule(matrix_engine='sme',tile=(16,64,32),workspace_reuse=True,state_rotation=True)).native(compiler))
                x=guarded_copy(rng.normal(0,.1,(17,19)).astype('f4'))
                b=guarded_copy(rng.normal(0,.02,(19,19)).astype('f4'))
                c=guarded_copy(rng.normal(0,.02,(19,19)).astype('f4'))
                count=guarded_copy(np.array(0,'i4'))
                outputs=[guarded_empty((17,19),'f4') for _ in executables]
                work=[guarded_empty(e.workspace_bytes,'u1') for e in executables]
                binding=dict(x=x.array,b=b.array,c=c.array,count=count.array)
                calls=[e.prepare(**binding,outputs=(o.array,),workspace=w.array)
                       for e,o,w in zip(executables,outputs,work)]
                for trips in (-1,0,1,3,5):
                    count.array[...]=trips
                    for repeat in range(2):
                        x.array[:]=rng.normal(0,.1,x.array.shape)
                        before=[v.array.copy() for v in (x,b,c)]
                        for call in calls:call()
                        np.testing.assert_array_equal(outputs[0].array.view('u4'),outputs[1].array.view('u4'))
                        np.testing.assert_allclose(outputs[1].array,graph.interpret(**binding)[0],rtol=4e-5,atol=4e-6)
                        for guard,saved in zip((x,b,c),before):np.testing.assert_array_equal(guard.array,saved)
                        for guard in (x,b,c,count,*outputs,*work):guard.check()
    def test_saved_snapshot_survives_write_and_fresh_snapshot_reloads(self):
        rng=np.random.default_rng(26110792)
        original=rng.normal(0,.1,(17,19)).astype('f4')
        weight=rng.normal(0,.02,(19,13)).astype('f4')
        other=rng.normal(0,.02,(19,13)).astype('f4')
        for backend in ('c','llvm'):
            actual=[]
            for active in (False,True):
                compiler=Compiler(cache_dir=ROOT/f'cache-snapshot-{backend}-{active}')
                a=guarded_copy(original);b=guarded_copy(weight);c=guarded_copy(other);out=guarded_empty((17,13),'f4')
                with nullcontext() if active else disabled():
                    with jit(snapshots,compiler=compiler,backend=backend) as fn:
                        exe=fn[(1,)].compile(a.array,b.array,c.array,out.array)
                        work=guarded_empty(exe.workspace_bytes,'u1')
                        with exe.prepare(a.array,b.array,c.array,out.array,workspace=work.array) as call:
                            for repeat in range(2):
                                a.array[:]=original*(repeat+1)
                                saved=a.array.copy()
                                call()
                                expected=saved.astype('f8')@weight.astype('f8')+saved.astype('f8')@other.astype('f8')+(saved+np.float32(1.)).astype('f8')@weight.astype('f8')
                                np.testing.assert_allclose(out.array,expected,rtol=4e-5,atol=4e-6)
                                np.testing.assert_array_equal(a.array,saved+np.float32(1.))
                                np.testing.assert_array_equal(b.array,weight);np.testing.assert_array_equal(c.array,other)
                                actual.append(out.array.copy())
                                for guard in (a,b,c,out,work):guard.check()
            for i in range(2):np.testing.assert_array_equal(actual[i].view('u4'),actual[i+2].view('u4'))
if __name__=='__main__':
    unittest.main(verbosity=2)
