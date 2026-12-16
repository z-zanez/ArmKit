"""Automatic affine arithmetic widths follow vector geometry, not shape tables."""
import os
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel,Schedule,Target,input_tensor
from aks.affine_vector_width import select_schedule


def graph(shape=(7,33)):
    sources=[input_tensor('x'+str(i),(*shape[:-1],shape[-1]+1)) for i in range(4)]
    weight=input_tensor('weight',(*shape[:-1],1))
    terms=[(x[...,1:]-x[...,:-1])*(i+1.) for i,x in enumerate(sources)]
    return Kernel('affine_arithmetic',(sum(terms)*weight,))


class AffineVectorWidthTests(unittest.TestCase):
    def test_vector_lengths_and_tail_coverage(self):
        for bits in (128,384,512,1024,2048):
            lanes=bits//32
            target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=bits)
            for columns in (2*lanes-1,3*lanes+1):
                kernel=graph((64,columns))
                schedule=select_schedule(kernel,target)
                self.assertIsNotNone(schedule)
                self.assertIn(schedule.tile[1],(2*lanes,3*lanes,4*lanes))
                self.assertEqual((schedule.tile[0],schedule.tile[2]),(1,1))
                self.assertEqual(schedule.math_mode,'strict')
                from aks.arm import lower_sve
                from aks.arm_codegen import VectorCEmitter,VectorLLVMEmitter
                program=lower_sve(kernel,schedule,target)
                self.assertEqual(program.workspace_bytes,0)
                for emitter in (VectorCEmitter,VectorLLVMEmitter):emitter().emit(program)
            self.assertIsNone(select_schedule(graph((64,9*lanes-1)),target))

    def test_no_expansion_without_loop_savings(self):
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        for shape in ((1,1),(64,16),(0,33),(8,17,129),(4,1025)):
            self.assertIsNone(select_schedule(graph(shape),target))
        self.assertIsNone(select_schedule(graph(),Target('x86_64-linux-gnu')))

    def test_other_math_and_transcendental_fusion_keep_preceding_policy(self):
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        x=input_tensor('x',(64,34))
        shared=x[:,1:]+x[:,:-1]
        for result in (shared.exp(),shared/2,shared.sqrt(),shared.cast('f64'),shared.sum(0)):
            self.assertIsNone(select_schedule(Kernel('other_math',result),target))
        from aks.output_fusion import output_groups
        from aks.transforms import common_subexpressions
        value=graph().outputs[0].exp()
        kernel=common_subexpressions(Kernel('retained_fusion',(value+1,value*2)))
        self.assertTrue(any(len(g)>1 for g in output_groups(kernel.outputs,{})))
        self.assertIsNone(select_schedule(kernel,target))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm worker')
class NativeAffineVectorWidthTests(unittest.TestCase):
    def test_normal_planning_strides_outputs_and_explicit_schedule(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'affine-width')
        for shape in ((7,19),(3,7,33),(64,49)):
            kernel=graph(shape)
            raw={n.attr('name'):np.linspace(-1,1,np.prod(n.shape),dtype='f4').reshape(n.shape)
                 for n in kernel.inputs}
            for backend in ('c','llvm'):
                planned=compiler.plan(kernel,backend=backend,target=Target.host())
                self.assertGreater(planned['schedule']['tile'][1],Target.host().sve_bits//32)
                explicit=Schedule(matrix_engine='sve',tile=(1,Target.host().sve_bits//32,1),output_layout='strided')
                old=compiler.build(kernel,backend=backend,schedule=explicit)
                schedule=replace(Schedule(**planned['schedule']),output_layout='strided',workspace_reuse=True)
                exe=compiler.build(kernel,backend=backend,schedule=schedule)
                self.assertEqual(exe.workspace_bytes,0)
                for mode in ('plain','reverse','padded'):
                    inputs={n:v if mode=='plain' else v[...,::-1] if mode=='reverse' else np.ascontiguousarray(v.swapaxes(-1,-2)).swapaxes(-1,-2) for n,v in raw.items()}
                    outputs=[destination(n.shape,'f4',mode) for n in kernel.outputs]
                    old_storage=[np.empty(n.shape,'f4') for n in kernel.outputs]
                    old_call=old.prepare(**inputs,outputs=old_storage)
                    call=exe.prepare(**inputs,outputs=[v[1] for v in outputs])
                    for _ in range(2):
                        old_call();call()
                        for (owner,got,touched),want in zip(outputs,old_storage):
                            np.testing.assert_array_equal(got.view('u4'),want.view('u4'))
                            np.testing.assert_array_equal(owner[~touched],93)
