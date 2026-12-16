"""Odd-width compact producers preserve arithmetic and deployment contracts."""
from contextlib import ExitStack, contextmanager, nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import (Buffer, Tile, Schedule, FunctionBundle, OperatorBundle,
                 bfloat16_dtype, export_bundle, jit, load_block, program_id, store_block)
from aks.arm_pipeline import planned_arm_program
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.consumer_packing import select_operands as candidate_select
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty
from test_consumer_packing import recurrence
from test_auto_schedule import TARGET

@contextmanager
def previous():
    def prior(driver, group, producer, **kwargs):
        return None if producer.shape[-1]%2 else candidate_select(driver,group,producer,**kwargs)
    with patch('aks.consumer_packing.select_operands',side_effect=prior):
        yield

def projection(x:Buffer,b:Buffer,out:Buffer,rows=Tile('out',1),precision='f16'):
    head,first=program_id(1),program_id(0)*rows
    k,n=x.shape[2],b.shape[2]
    value=load_block(x,(head,first,0),(1,rows,k)).reshape(rows,k)
    weight=load_block(b,(head,0,0),(1,k,n)).reshape(k,n)
    p=(value*.01).exp()
    total=p.sum(1,keepdims=True)
    result=p.cast(precision)@weight + total*.001
    store_block(out,(head,first,0),result.reshape(1,rows,n))

def launch(meta):
    return ((meta['out'].shape[1]+meta['rows']-1)//meta['rows'],meta['out'].shape[0])


class OddCompactTests(unittest.TestCase):
    def test_source(self):
        for dtype in ('f16','bf16'):
            schedule=Schedule(matrix_engine='sme',bf16_mode='sme-standard' if dtype=='bf16' else 'strict',
                              workspace_reuse=True,state_rotation=True)
            for m,k in ((17,33),(33,65),(16,32),(32,64)):
                graph=recurrence(dtype,m,k)
                with previous(): old=planned_arm_program(graph,'llvm',schedule,TARGET)
                new=planned_arm_program(graph,'llvm',schedule,TARGET)
                for emitter in (ArmCEmitter,ArmLLVMEmitter):
                    a,b=emitter().emit(old),emitter().emit(new)
                    if k%2:self.assertNotEqual(a,b)
                    else:self.assertEqual(a,b)
                if k%2:self.assertLess(new.workspace_bytes,old.workspace_bytes)
                print('SOURCE_PASS',dtype,m,k,old.workspace_bytes,new.workspace_bytes,flush=True)
    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
    def test_native(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(26110867)
        for backend in ('c','llvm'):
            for dtype in ('f16','bf16'):
                half='f2' if dtype=='f16' else bfloat16_dtype()
                for rows,width in ((17,1),(17,15),(17,17),(19,31),(33,65),(64,129)):
                    graph=recurrence(dtype,rows,width)
                    schedule=Schedule(matrix_engine='sme',bf16_mode='sme-standard' if dtype=='bf16' else 'strict',
                                      workspace_reuse=True,state_rotation=True)
                    pair=[]
                    for enabled in (False,True):
                        with nullcontext() if enabled else previous():
                            exe=compiler.build(graph,backend=backend,schedule=schedule)
                        if enabled:
                            path=root/f'export-{backend}-{dtype}-{rows}-{width}'
                            export_bundle(exe,path);exe=OperatorBundle(path).load()
                        pair.append(exe)
                    x=guarded_copy(np.zeros((rows,width),'f4'))
                    b=guarded_copy(np.zeros((width,width),half))
                    trips=guarded_copy(np.array(0,'i4'))
                    outputs=[guarded_empty(x.array.shape,'f4') for _ in pair]
                    scratch=[guarded_empty((e.workspace_bytes,),'u1') for e in pair]
                    calls=[e.prepare(x=x.array,weight=b.array,trips=trips.array,
                        outputs=(o.array,),workspace=w.array) for e,o,w in zip(pair,outputs,scratch)]
                    for count in (-1,0,1,3):
                        trips.array[...]=count;x.array[:]=rng.normal(0,.2,x.array.shape)
                        b.array[:]=rng.normal(0,.01,b.array.shape)
                        expected=x.array.astype('f8')
                        for _ in range(max(0,count)):
                            p=np.exp(expected*.01)
                            expected=(p.astype(half).astype('f8')@b.array.astype('f8')+p.sum(1,keepdims=True)*.001).astype('f4').astype('f8')
                        for call,w in zip(calls,scratch):w.array.fill(0xa5);call()
                        np.testing.assert_array_equal(outputs[0].array,outputs[1].array)
                        error=np.linalg.norm(outputs[1].array-expected)/max(np.linalg.norm(expected),1e-30)
                        self.assertLess(error,.005)
                        for allocation in (x,b,trips,*outputs,*scratch):allocation.check()
                    self.assertLessEqual(pair[1].workspace_bytes,pair[0].workspace_bytes)
                    print('NATIVE_PASS',backend,dtype,rows,width,[e.workspace_bytes for e in pair],flush=True)


def guarded(x:Buffer,b:Buffer,out:Buffer,count,enabled,precision='f16',ordered=False):
    value=load_block(x,(0,0),x.shape)
    weight=load_block(b,(0,0),b.shape)
    for i in range(count):
        if enabled:
            p=(value*.01).exp()
            total=p.sum(1,keepdims=True,order='ordered' if ordered else 'reassociated')
            value=p.cast(precision)@weight+total*.001
    store_block(out,(0,0),value)

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeOddCompactSafety(unittest.TestCase):
    def test_conditional_loop_and_special_values(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS']);compiler=Compiler(cache_dir=root/'safety')
        rng=np.random.default_rng(26110899)
        for backend in ('c','llvm'):
            for dtype in ('f16','bf16'):
                half='f2' if dtype=='f16' else bfloat16_dtype()
                for ordered in (False,True):
                    x=guarded_copy(rng.normal(0,.2,(17,33)).astype('f4'))
                    b=guarded_copy((np.eye(33)*.01).astype(half))
                    count=np.array(0,'i4');enabled=np.array(False,'?')
                    with ExitStack() as stack:
                        calls=[];outputs=[]
                        for active in (False,True):
                            out=guarded_empty(x.array.shape,'f4')
                            with nullcontext() if active else previous():
                                fn=stack.enter_context(jit(guarded,compiler=compiler,backend=backend))
                                calls.append(stack.enter_context(fn.prepare(x.array,b.array,out.array,count,enabled,precision=dtype,ordered=ordered)))
                            outputs.append(out)
                        for flag in (False,True):
                            enabled[...]=flag
                            for trips in (-1,0,1,3):
                                count[...]=trips
                                x.array[:]=rng.normal(0,.2,x.array.shape)
                                for call in calls:call()
                                np.testing.assert_array_equal(outputs[0].array.view('u4'),outputs[1].array.view('u4'))
                                for a in (x,b,*outputs):a.check()
                        count[...]=1;enabled[...]=True
                        x.array.flat[:7]=[np.nan,np.inf,-np.inf,0.,-0.,1e-37,-1e-37]
                        for call in calls:call()
                        np.testing.assert_array_equal(outputs[0].array,outputs[1].array)
                        finite=np.isfinite(outputs[0].array)
                        np.testing.assert_array_equal(outputs[0].array.view('u4')[finite],outputs[1].array.view('u4')[finite])
                        for a in (x,b,*outputs):a.check()
    def test_grid_export(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS']);compiler=Compiler(cache_dir=root/'grid')
        rng=np.random.default_rng(26110888)
        for backend in ('c','llvm'):
            for dtype in ('f16','bf16'):
                half='f2' if dtype=='f16' else bfloat16_dtype()
                x=rng.normal(0,.2,(2,129,67)).astype('f4')
                b=rng.normal(0,.01,(2,67,35)).astype(half)
                out=np.empty((2,129,35),'f4')
                with jit(projection,compiler=compiler,backend=backend) as fn:
                    exe=fn[launch].compile(x,b,out,precision=dtype)
                    exe(x,b,out,precision=dtype)
                    path=exe.export(root/f'export-{backend}-{dtype}')
                    x[:]=-x
                    exe(x,b,out,precision=dtype);expected=out.copy()
                    with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('replay compiled')):
                        with FunctionBundle(path).load() as replay:replay(x,b,out,precision=dtype)
                    np.testing.assert_array_equal(out.view('u4'),expected.view('u4'))
