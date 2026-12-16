"""Native FP64 arithmetic and output layouts through ordinary planning."""
import os
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.sve_fp64_pointwise import eligible


def graph(shape):
    x=input_tensor('x',shape,'f64')
    scale=input_tensor('scale',(1,)*len(shape),'f64')
    bias=input_tensor('bias',(),'f64')
    shared=(x.abs()+bias).sqrt()/(scale+1.)
    return Kernel('fp64_outputs',(shared+x,shared-x,shared/scale))


class FP64MultiOutputTests(unittest.TestCase):
    def test_typed_operations_and_separate_output_shapes(self):
        x=input_tensor('x',(3,19),'f64')
        kernel=Kernel('different_shapes',(x/2.,x[1:,:].abs().sqrt(),x[:,1:]+1.))
        self.assertTrue(eligible(kernel))
        program=lower_sve(kernel,Schedule(matrix_engine='sve',tile=(1,32,1),output_layout='strided'),
            Target('aarch64-linux-gnu',features=('sve',),sve_bits=512))
        self.assertEqual(program.workspace_bytes,0)

    def test_only_a_single_terminal_sum_can_produce_a_scalar_or_reduced_row(self):
        x=input_tensor('x',(3,19),'f64')
        self.assertTrue(eligible(Kernel('reduce',x.sum(-1))))
        self.assertTrue(eligible(Kernel('scalar_sum',x[0].sum())))
        self.assertFalse(eligible(Kernel('outer',x.sum(0))))
        self.assertFalse(eligible(Kernel('mixed',(x.sum(-1),x))))
        self.assertFalse(eligible(Kernel('scalar',input_tensor('s',(),'f64')+1.)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class NativeFP64MultiOutputTests(unittest.TestCase):
    def test_auto_planning_layouts_special_values_and_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty,guarded_copy
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'fp64-outputs')
        for shape in ((0,9),(7,),(3,19)):
            kernel=graph(shape)
            for backend in ('c','llvm'):
                plan=compiler.plan(kernel,backend=backend,target=Target.host())
                self.assertEqual(plan['schedule']['matrix_engine'],'sve')
                schedule=replace(Schedule(**plan['schedule']),output_layout='strided')
                executable=compiler.build(kernel,backend=backend,schedule=schedule)
                self.assertEqual(executable.workspace_bytes,0)
                scalar=compiler.build(kernel,backend=backend,schedule=Schedule(output_layout='strided'))
                for step in (1,2,-1,-5):
                    width=shape[-1]
                    raw=np.arange(int(np.prod(shape[:-1]))*width*abs(step),dtype='float64').reshape((*shape[:-1],width*abs(step)))*.01
                    if raw.size:
                        values=np.array([0.,-0.,np.inf,-np.inf,np.nan,1e-310,-1e-310])
                        raw.flat[:min(raw.size,values.size)]=values[:min(raw.size,values.size)]
                    data=guarded_copy(raw)
                    view=data.array[...,::step]
                    arrays=dict(x=view,scale=np.full((1,)*len(shape),1.75),bias=np.array(.125))
                    result=[guarded_empty((*shape[:-1],width*2+1),'float64') for _ in range(3)]
                    outputs=tuple(item.array[...,1::2][...,::-1] for item in result)
                    call=executable.prepare(**arrays,outputs=outputs)
                    for repeat in range(2):
                        arrays['bias'][...]=.125+repeat*.25
                        expected=scalar(**arrays)
                        for out in result:out.array.fill(12345.)
                        call()
                        for got,want,storage in zip(outputs,expected,result):
                            np.testing.assert_array_equal(got,want)
                            finite=~np.isnan(want)
                            np.testing.assert_array_equal(got[finite].view('uint64'),want[finite].view('uint64'))
                            self.assertTrue(np.all(storage.array[...,::2]==12345.))
                            storage.check()
                        data.check()

    def test_different_shapes_use_distinct_stride_descriptors(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'fp64-shapes')
        x=input_tensor('x',(3,19),'f64')
        kernel=Kernel('different_shapes',(x/2.,x[1:,:].abs().sqrt(),x[:,1:]+1.))
        data=np.arange(57,dtype='float64').reshape(3,19)
        expected=kernel.interpret(x=data)
        for backend in ('c','llvm'):
            plan=compiler.plan(kernel,backend=backend,target=Target.host())
            executable=compiler.build(kernel,backend=backend,schedule=replace(Schedule(**plan['schedule']),output_layout='strided'))
            stores=[np.full((*value.shape[:-1],value.shape[-1]*3),-987.,dtype='float64') for value in expected]
            outputs=tuple(store[...,::3] for store in stores)
            executable.prepare(x=data,outputs=outputs)()
            for out,want,store in zip(outputs,expected,stores):
                np.testing.assert_array_equal(out,want)
                self.assertTrue(np.all(store[...,1::3]==-987.))
                self.assertTrue(np.all(store[...,2::3]==-987.))
