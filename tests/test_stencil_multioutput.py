"""Multi-output affine reads preserve strides, projections and write bounds."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor, select
from aks.arm import lower_sve
from aks.access_analysis import AccessAnalysis
from aks.interpreter import interpret
from aks.sve_affine_reads import eligible


def graph(shape):
    a=input_tensor('a',shape)
    m=input_tensor('m',(shape[0],shape[2]))
    x=a[:-1,:,:-1]+a[1:,:,:-1]+a[:-1,:,1:]+a[1:,:,1:]
    factor=((1/m[:-1,:-1]).sqrt()*m[:-1,:-1]/2).reshape((shape[0]-1,1,shape[2]-1))
    value=(x*x+1).sqrt()*factor
    value=select(value<10,value,10)
    return Kernel('neighbor_outputs',(value,value*.5,1/(1+a[1:,:,:-1]+a[:-1,:,:-1])))


class MultiOutputTests(unittest.TestCase):
    def test_nested_transposed_input_column_traversal(self):
        x=input_tensor('x',(23,41))
        view=x[::2,::-1].T[::2,::-1].T
        kernel=Kernel('nested_column',(view+.25)*2)
        lower_sve(kernel,Schedule(matrix_engine='sve',tile=(1,32,1),output_layout='strided'),
            Target('aarch64-linux-gnu',features=('sve',),sve_bits=512))

    def test_singleton_projection_and_non_affine_rejection(self):
        x=input_tensor('x',(3,7))
        a=AccessAnalysis()
        reads=a.reads((x*x).reshape((3,1,7)).broadcast_to(3,5,7))
        self.assertIsNotNone(reads)
        self.assertTrue(all(r.axes[1].constant for r in reads))
        self.assertIsNone(a.reads((x*x).reshape((7,3))))

    def test_zero_scratch_and_masked_outputs(self):
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        schedule=Schedule(matrix_engine='sve',tile=(1,16,1),output_layout='strided')
        for shape in ((4,3,18),(4,5,34),(1,3,18)):
            kernel=graph(shape)
            self.assertTrue(eligible(kernel,schedule))
            program=lower_sve(kernel,schedule,target)
            self.assertEqual(program.workspace_bytes,0)
            self.assertFalse(program.preparations)

    def test_broadcast_work_is_outside_repeated_loop(self):
        from aks.sve_broadcast_reuse import output
        from aks.sve_affine_reads import AffineReadLowerer
        from aks.transforms import common_subexpressions
        from test_sve_exp import instructions
        kernel=common_subexpressions(graph((4,5,34)))
        lowerer=AffineReadLowerer(kernel,Schedule(matrix_engine='sve',tile=(1,16,1)),
            Target('aarch64-linux-gnu',features=('sve',),sve_bits=512))
        lowerer.contiguous_reads=True
        lowerer.read_axes=set()
        body=output(lowerer,tuple(enumerate(kernel.outputs[:2])))
        self.assertIsNotNone(body)
        loops=[i for i in instructions(body) if i.op=='for' and i.attrs['extent']==5]
        self.assertEqual(len(loops),1)
        inner_ops=[i.op for i in instructions(loops[0].body)]
        self.assertNotIn('arm_div',inner_ops)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','requires allocated SVE node')
class NativeMultiOutputTests(unittest.TestCase):
    def test_strides_projection_and_guards(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'multi-stencil')
        target=Target.host()
        for shape in ((4,3,18),(3,5,34)):
            kernel=graph(shape)
            rng=np.random.default_rng(83)
            for step in (1,-1,2,5):
                magnitude=abs(step)
                a=rng.random((*shape[:-1],shape[-1]*magnitude),dtype=np.float32)[...,::magnitude]
                m=rng.random((shape[0],shape[2]*magnitude),dtype=np.float32)[:,::magnitude]+1
                if step<0:a,m=a[...,::-1],m[:,::-1]
                arrays=dict(a=a,m=m)
                expected=interpret(kernel,arrays)
                for backend in ('c','llvm'):
                    plan=compiler.plan(kernel,backend=backend,target=target)
                    schedule=replace(Schedule(**plan['schedule']),output_layout='strided')
                    exe=compiler.build(kernel,schedule=schedule,backend=backend,target=target)
                    self.assertEqual(exe.workspace_bytes,0)
                    storage=[np.full((*x.shape[:-1],x.shape[-1]*2+1),-123,dtype=x.dtype) for x in expected]
                    outputs=[x[...,1::2][...,::-1] for x in storage]
                    exe.prepare(**arrays,outputs=outputs)()
                    for actual,want,raw in zip(outputs,expected,storage):
                        np.testing.assert_allclose(actual,want,rtol=2e-6,atol=1e-7)
                        np.testing.assert_array_equal(raw[...,::2],-123)
