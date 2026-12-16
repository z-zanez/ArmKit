"""Fused width selection accounts for live values rather than output count."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel,Schedule,Target,input_tensor,select
from aks.ir import as_tensor
from aks.affine_vector_width import group_pressure,select_schedule
from aks.output_fusion import output_groups
from aks.transforms import common_subexpressions

def paired(shape):
    x=input_tensor('x',(*shape[:-1],shape[-1]+3))
    a,b,c,d=(x[...,i:i+shape[-1]] for i in range(4))
    sign=select(a.bitcast('i32')<0,as_tensor(-1.,'f32'),1.)
    low=.5*(1.+sign)*b+.5*(1.-sign)*c
    high=((a+b)*.7-(c+d)*.2)+sign*((d-b)*.1)-low
    return Kernel('fused_pair',(high,low))

def arithmetic(shape):
    inputs=[input_tensor('x'+str(i),(*shape[:-1],shape[-1]+1)) for i in range(4)]
    shared=sum((i+1.)*(x[...,1:]+x[...,:-1]) for i,x in enumerate(inputs))
    return Kernel('shared_arithmetic',(shared*.5,shared+1,shared*2-1))

def frontiers(shape,count=16):
    inputs=[input_tensor('x'+str(i),(*shape[:-1],shape[-1]+1)) for i in range(count)]
    values=[x[...,1:]+x[...,:-1] for x in inputs]
    return Kernel('wide_frontier',(sum(select(v>0,v,0.) for v in values),
                                   sum(select(v<0,v,0.) for v in values)))

class FusedVectorWidthTests(unittest.TestCase):
    def test_bitcast_aliases_share_register_storage(self):
        x=input_tensor('x',(17,))
        self.assertEqual(group_pressure(((0,x),(1,x.bitcast('i32')))),group_pressure(((0,x),)))
        self.assertEqual(group_pressure(((0,x),(1,x))),group_pressure(((0,x),)))

    def test_shared_constants_and_short_rows_across_vector_lengths(self):
        for bits in (128,384,512,1024,2048):
            target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=bits)
            kernel=common_subexpressions(paired((64,2*(bits//32)-1)))
            groups=output_groups(kernel.outputs,{})
            self.assertEqual([len(g) for g in groups],[2])
            z,c,p=group_pressure(groups[0])
            self.assertGreater(c,0)
            schedule=select_schedule(kernel,target)
            self.assertIsNotNone(schedule)
            width=schedule.tile[1]//(bits//32)
            self.assertGreater(width,1)
            self.assertLessEqual(width*z+c,24)
            self.assertLessEqual(width*p,8)

    def test_long_rows_and_large_shared_frontiers_retain_policy(self):
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        for kernel in (paired((64,129)),frontiers((64,31)),paired((0,31)),paired((7,19)),arithmetic((7,19))):
            self.assertIsNone(select_schedule(kernel,target))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm worker')
class NativeFusedVectorWidthTests(unittest.TestCase):
    def test_normal_planning_special_values_and_output_views(self):
        from dataclasses import replace
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'fused-width')
        values=np.array([0.,-0.,1.,-1.,np.inf,-np.inf,np.nan,1.e-38,-1.e-38],dtype='f4')
        for build in (paired,arithmetic):
            kernel=build((64,31))
            raw={n.attr('name'):np.resize(values,np.prod(n.shape)).reshape(n.shape) for n in kernel.inputs}
            for backend in ('c','llvm'):
                plan=compiler.plan(kernel,backend=backend,target=Target.host())
                self.assertGreater(plan['schedule']['tile'][1],Target.host().sve_bits//32)
                old=compiler.build(kernel,backend=backend,schedule=Schedule(matrix_engine='sve',tile=(1,Target.host().sve_bits//32,1),output_layout='strided'))
                exe=compiler.build(kernel,backend=backend,schedule=replace(Schedule(**plan['schedule']),output_layout='strided'))
                self.assertEqual(exe.workspace_bytes,0)
                for layout in ('plain','reverse','padded'):
                    inputs={n:v if layout=='plain' else v[...,::-1] if layout=='reverse' else np.ascontiguousarray(v.T).T for n,v in raw.items()}
                    before={n:v.view('u4').copy() for n,v in inputs.items()}
                    originals=[np.empty(n.shape,'f4') for n in kernel.outputs]
                    destinations=[destination(n.shape,'f4',layout) for n in kernel.outputs]
                    prior=old.prepare(**inputs,outputs=originals)
                    call=exe.prepare(**inputs,outputs=[d[1] for d in destinations])
                    for _ in range(2):
                        prior();call()
                        for (storage,actual,touched),wanted in zip(destinations,originals):
                            np.testing.assert_array_equal(actual.view('u4'),wanted.view('u4'))
                            np.testing.assert_array_equal(storage[~touched],93)
                        for n,v in inputs.items():np.testing.assert_array_equal(v.view('u4'),before[n])
