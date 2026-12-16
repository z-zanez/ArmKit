"""Physical compact capacity preserves existing consumer proofs."""
from contextlib import contextmanager
from unittest.mock import patch
from aks import Buffer,Tile,load_block,store_block,program_id
from aks.consumer_packing import select_operands as candidate_select

@contextmanager
def previous():
    with patch('aks.consumer_packing.uncached_producer',return_value=None):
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
import os,unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack,nullcontext
import numpy as np
from aks import Buffer,load_block,store_block,jit,FunctionBundle,bfloat16_dtype
from aks.runtime import Compiler
from aks.testing import guarded_copy,guarded_empty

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
class NativeCompactBudgetTests(unittest.TestCase):
    def test_conditional_loop_and_special_values(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS']);compiler=Compiler(cache_dir=root/'safety')
        rng=np.random.default_rng(26110899)
        for backend in ('c','llvm'):
            for dtype in ('f16','bf16'):
                half='f2' if dtype=='f16' else bfloat16_dtype()
                for ordered in (False,True):
                    x=guarded_copy(rng.normal(0,.2,(64,289)).astype('f4'))
                    b=guarded_copy((np.eye(289)*.01).astype(half))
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
                x=rng.normal(0,.2,(2,433,289)).astype('f4')
                b=rng.normal(0,.01,(2,289,81)).astype(half)
                out=np.empty((2,433,81),'f4')
                with jit(projection,compiler=compiler,backend=backend) as fn:
                    exe=fn[launch].compile(x,b,out,precision=dtype)
                    exe(x,b,out,precision=dtype)
                    path=exe.export(root/f'export-{backend}-{dtype}')
                    x[:]=-x
                    exe(x,b,out,precision=dtype);expected=out.copy()
                    with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('replay compiled')):
                        with FunctionBundle(path).load() as replay:replay(x,b,out,precision=dtype)
                    np.testing.assert_array_equal(out.view('u4'),expected.view('u4'))

from types import SimpleNamespace
from aks import Kernel, input_tensor
from aks.consumer_packing import uncached_producer
from aks.region_operands import operand_consumers

class CompactBudgetTests(unittest.TestCase):
    def graph(self, rows, width, *, extra=False):
        p=input_tensor('x',(rows,width)).exp()
        q=p.cast('f16')
        product=q@input_tensor('w',(width,17),'f16')
        total=p.sum(1,keepdims=True)
        graph=Kernel('budget',(product,total,p+p) if extra else (product,total))
        driver=SimpleNamespace(region_vectorize=True,compact_operands={},resident_matrices={},
            materialized={},packing_outputs=set(graph.outputs),packing_once=set(),packed_read_operands={},
            packing_consumers=operand_consumers(graph.nodes),completed_capture_effect=lambda _:False,
            target=SimpleNamespace(sve_bits=512,sme_bits=512))
        return driver,p,q,product,total
    def test_physical_capacity_and_small_existing_domain(self):
        for rows,width,wanted in ((64,289,True),(96,321,True),(32,513,True),
                                  (64,512,True),(64,513,False),(32,67,False),(96,385,False)):
            driver,p,q,product,total=self.graph(rows,width)
            self.assertIs(uncached_producer(driver,(total,)),p if wanted else None)
    def test_reserved_consumer_is_not_completed_execution(self):
        driver,p,q,product,total=self.graph(64,289)
        driver.materialized[product]=(0,'f32')
        self.assertIs(uncached_producer(driver,(total,)),p)
        driver.materialized[p]=(4096,'f32')
        self.assertIsNone(uncached_producer(driver,(total,)))
    def test_closed_uses_and_invariants(self):
        driver,p,q,product,total=self.graph(64,289,extra=True)
        self.assertIsNone(uncached_producer(driver,(total,)))
        driver,p,q,product,total=self.graph(64,289)
        for once in ((p,),(total,)):
            self.assertIsNone(uncached_producer(driver,(total,),once=once))
        for field,value in (('packing_once',{q}),('packed_read_operands',{q:0}),
                            ('resident_matrices',{product:object()}),('region_vectorize',False)):
            prior=getattr(driver,field);setattr(driver,field,value)
            self.assertIsNone(uncached_producer(driver,(total,)))
            setattr(driver,field,prior)
        driver.target.sve_bits=128
        self.assertIsNone(uncached_producer(driver,(total,)))
