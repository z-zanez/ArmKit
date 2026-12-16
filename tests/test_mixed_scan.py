import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,arange,for_loop,gather,input_tensor,select
from aks.sve_reduction_group import reduction_groups

def separate_groups(nodes,*args,**kwargs):
    return tuple((node,) for node in nodes)

def graph(shape,axis,loop=False):
    x=input_tensor('x',shape)
    coordinate=arange(shape[axis]).reshape(tuple(shape[axis] if i==axis else 1 for i in range(len(shape))))
    def stats(value):
        wet=value>0
        low=select(wet,coordinate,shape[axis]).min(axis,True)
        high=select(wet,coordinate,-1).max(axis,True)
        # This dependent pointwise node must not prevent independent scans merging.
        span=(high-low).cast('f32')
        total=select(wet,value,0).sum(axis,True,order='ordered')
        return low,high,total,span
    if loop:
        count=input_tensor('count',(),'i32')
        def body(i,value):
            low,high,total,span=stats(value)
            return value*.5+total/(span.abs()+1)*.01
        result=for_loop(count,x,body)
        return Kernel('mixed_scan_loop',result)
    low,high,total,span=stats(x)
    return Kernel('mixed_scan',(low,high,span,total))

class MixedScanTests(unittest.TestCase):
    def test_mixed_nonterminal_scans_group(self):
        for shape,axis in (((7,17),0),((2,7,33),1),((7,2,33),0)):
            kernel=graph(shape,axis)
            groups=reduction_groups(kernel.nodes,{})
            mixed=[g for g in groups if len({n.dtype.value for n in g})>1]
            self.assertEqual(len(mixed),1)
            self.assertEqual(len(mixed[0]),3)

    def test_terminal_axis_and_dependent_gather_do_not_mix(self):
        kernel=graph((7,17),1)
        self.assertFalse(any(len({n.dtype.value for n in g})>1 for g in reduction_groups(kernel.nodes,{})))
        x=input_tensor('x',(7,17))
        index=select(x>0,arange(7).reshape(7,1),6).min(0,True)
        addresses=(arange(7).reshape(7,1)+index)*17+arange(17)
        read=gather(x.reshape(119),addresses,mask=addresses<119)
        result=(read+x*.01).sum(0,True,order='ordered')
        kernel=Kernel('dependent_gather',(index,result))
        groups=reduction_groups(kernel.nodes,{x})
        self.assertFalse(any(index in g and result in g for g in groups))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
    def test_integer_wrap_and_float_precision_remain_distinct(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'mixed-integer')
        x=input_tensor('x',(7,17),'i32')
        real=x.cast('f32')
        kernel=Kernel('mixed_integer',(x.sum(0),x.max(0),real.sum(0,order='ordered'),real.min(0)))
        values=np.resize(np.array([2147483647,-2147483648,1,-1,0,99999],'i4'),(7,17))
        for backend in ('c','llvm'):
            schedule=Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
            after=compiler.build(kernel,backend=backend,schedule=schedule)
            with patch('aks.sve_reduction_group.reduction_groups',separate_groups):
                before=compiler.build(kernel,backend=backend,schedule=schedule)
            self.assertNotEqual(after.metadata['library_sha256'],before.metadata['library_sha256'])
            for view in (values,values[:,::-1],np.asfortranarray(values)):
                for a,b in zip(after(x=view),before(x=view)):
                    np.testing.assert_array_equal(a.view('u4'),b.view('u4'))


    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
    def test_native_mixed_scans_and_recurrence(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'mixed')
        for shape,axis in (((7,17),0),((2,7,33),1),((7,2,33),0)):
            for loop in (False,True):
                kernel=graph(shape,axis,loop)
                for backend in ('c','llvm'):
                    schedule=Schedule(**compiler.plan(kernel,backend=backend)['schedule'])
                    current=compiler.build(kernel,backend=backend,schedule=schedule)
                    with patch('aks.sve_reduction_group.reduction_groups',separate_groups):
                        previous=compiler.build(kernel,backend=backend,schedule=schedule)
                    self.assertNotEqual(current.metadata['library_sha256'],previous.metadata['library_sha256'])
                    values=np.linspace(-1,1,np.prod(shape),dtype='f4').reshape(shape)
                    inputs=dict(x=values[...,::-1])
                    if loop:inputs['count']=np.array(0,'i4')
                    outputs=[guarded_empty(n.shape,'f4' if n.dtype.floating else 'i4') for n in kernel.outputs]
                    workspace=guarded_empty((current.workspace_bytes,),'u1')
                    call=current.prepare(**inputs,outputs=tuple(g.array for g in outputs),workspace=workspace.array)
                    for steps in ((0,1,4) if loop else (1,)):
                        if loop:inputs['count'][...]=steps
                        for special in (False,True):
                            values[:]=np.linspace(-1,1,np.prod(shape),dtype='f4').reshape(shape)
                            if special:values.flat[::19]=np.nan;values.flat[1::19]=np.inf
                            before=values.copy()
                            expected=previous(**inputs)
                            for repeat in range(2):
                                for actual,wanted in zip(call(),expected):
                                    np.testing.assert_array_equal(np.isnan(actual),np.isnan(wanted))
                                    mask=~np.isnan(wanted)
                                    np.testing.assert_array_equal(actual[mask].view('u4'),wanted[mask].view('u4'))
                                for guard in (*outputs,workspace):guard.check()
                                np.testing.assert_array_equal(values.view('u4'),before.view('u4'))
