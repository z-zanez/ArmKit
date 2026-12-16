"""Reuse proven row envelopes without dropping cached stores or extrema inputs."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, arange, cond, gather, input_tensor, select


def graph(height,width,operation='min',*,cached=True,valid=True):
    x=input_tensor('x',(height,width))
    mask=input_tensor('mask',(height,width),'i32')
    fallback=input_tensor('fallback',(width,))
    flag=input_tensor('flag',(),'bool')
    wet=mask>0
    row=arange(height).reshape(height,1)
    lower=select(wet,row,height-1 if valid else -1).min(0)
    upper=select(wet,row,-1).max(0)
    def body(a,b,c,offset):
        active=b>0
        speed=select(active,a**.37,0.)
        value=select(active,1./(speed+offset),c)
        result=getattr(value,operation)(0)
        if not cached: return result
        shifted=gather(speed.reshape(height*width),
            ((arange(height).reshape(height,1)+1)%height)*width+arange(width))
        return result,shifted
    outputs=cond(flag,lambda a,b,c:body(a,b,c,.5),lambda a,b,c:body(a,b,c,.75),
                 captures=(x,mask,fallback))
    return Kernel('bounded_extrema',(lower,upper,*(outputs if isinstance(outputs,tuple) else (outputs,))))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class PredicateBoundsTests(unittest.TestCase):
    def test_cached_strides_masks_and_special_values(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'bounds')
        for height,width in ((36,1),(36,7),(36,16),(36,17),(65,33),(36,65)):
            for operation in ('min','max'):
                kernel=graph(height,width,operation)
                for backend in ('c','llvm'):
                    schedule=replace(Schedule(**compiler.plan(kernel,backend=backend)['schedule']),output_layout='strided')
                    with patch('aks.predicate_bounds.lower',return_value=None):
                        old=compiler.build(kernel,backend=backend,schedule=schedule)
                    new=compiler.build(kernel,backend=backend,schedule=schedule)
                    if width in (17,33):
                        self.assertNotEqual(old.metadata['library_sha256'],new.metadata['library_sha256'])
                    outputs=[guarded_empty((2*int(np.prod(n.shape)),),{'f32':'f4','i32':'i4'}[n.dtype.value]) for n in kernel.outputs]
                    for g in outputs:g.array.fill(-123)
                    views=tuple(g.array[::2].reshape(n.shape) for g,n in zip(outputs,kernel.outputs))
                    workspace=guarded_empty((new.workspace_bytes,),'u1')
                    x=np.linspace(.01,4,height*width,dtype='f4').reshape(height,width)[:,::-1]
                    mask=np.zeros((height,width),'i4')
                    fallback=np.resize(np.array([0.,-0.,np.inf,-np.inf,np.nan,3.],'f4'),width)
                    flag=np.array(True)
                    arrays=dict(x=x,mask=mask,fallback=fallback,flag=flag)
                    call=new.prepare(**arrays,outputs=views,workspace=workspace.array)
                    for scenario in range(6):
                        mask[:]=0
                        if scenario==1:mask[:]=1
                        elif scenario==2:mask[height//2]=1
                        elif scenario==3:mask[3:7,::2]=1
                        elif scenario==4:mask[[0,height-1],:]=1
                        elif scenario==5:mask[height//3:height//2]=1
                        flag[...]=scenario%2==0
                        if scenario==5:x[::3,::5]=np.nan
                        wanted=old(**arrays)
                        for actual,reference in zip(call(),wanted):
                            if actual.dtype.kind=='f':
                                np.testing.assert_array_equal(np.isnan(actual),np.isnan(reference))
                                valid=~np.isnan(reference)
                                np.testing.assert_array_equal(actual[valid].view('u4'),reference[valid].view('u4'))
                            else:np.testing.assert_array_equal(actual,reference)
                        workspace.check()
                        for output in outputs:
                            output.check()
                            np.testing.assert_array_equal(output.array[1::2],-123)

    def test_invalid_bound_keeps_prior_source(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'unchanged')
        kernel=graph(36,17,valid=False)
        for backend in ('c','llvm'):
            schedule=Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
            with patch('aks.predicate_bounds.lower',return_value=None):
                old=compiler.inspect(kernel,backend=backend,schedule=schedule)
            new=compiler.inspect(kernel,backend=backend,schedule=schedule)
            self.assertEqual(old.source_hashes,new.source_hashes)

    def test_loop_replay_and_export(self):
        from aks import while_loop, export_bundle, load_bundle
        from aks.ir import as_tensor
        from aks.runtime import Compiler
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'loops'
        compiler=Compiler(cache_dir=root/'cache')
        height,width=36,17
        x=input_tensor('x',(height,width))
        steps=input_tensor('steps',(),'i32')
        zero=arange(width).cast('f32')*0
        def condition(i,q,r,count):return i<count
        def advance(i,q,r,count):
            wet=q>1.
            row=arange(height).reshape(height,1)
            low=select(wet,row,height-1).min(0)
            high=select(wet,row,-1).max(0)
            result=cond((high>=low).cast('i32').max(0)>0,
                lambda a,b:select(b,1./(a**.37+.5),3.).min(0),
                lambda a,b:arange(width).cast('f32')*0+3.,captures=(q,wet))
            return i+1,q*.5,result
        values=while_loop(condition,(as_tensor(0,'i32'),x,zero),advance,captures=(steps,))
        kernel=Kernel('bounded_loop',(values[1],values[2]))
        arrays=dict(x=np.linspace(.2,8,height*width,dtype='f4').reshape(height,width)[:,::-1],
                    steps=np.array(0,'i4'))
        for backend in ('c','llvm'):
            schedule=Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
            with patch('aks.predicate_bounds.lower',return_value=None):
                old=compiler.build(kernel,backend=backend,schedule=schedule)
            new=compiler.build(kernel,backend=backend,schedule=schedule)
            self.assertNotEqual(old.metadata['library_sha256'],new.metadata['library_sha256'])
            call=new.prepare(**arrays)
            for count in (0,1,4,7,0,3):
                arrays['steps'][...]=count
                for got,want in zip(call(),old(**arrays)):
                    np.testing.assert_array_equal(got.view('u4'),want.view('u4'))
            path=export_bundle(new,root/backend)
            with patch('aks.runtime.Toolchain.discover',side_effect=AssertionError('compiler discovery')):
                for got,want in zip(load_bundle(path)(**arrays),old(**arrays)):
                    np.testing.assert_array_equal(got.view('u4'),want.view('u4'))
