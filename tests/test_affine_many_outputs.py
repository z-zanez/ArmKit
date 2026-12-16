"""Input geometry is independent of the bounded output fusion groups."""
from dataclasses import replace
from pathlib import Path
import os
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,Target,input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter,VectorLLVMEmitter
from aks.output_fusion import output_groups
from aks.sve_affine_reads import eligible as current_eligible

def previous_eligible(kernel,schedule):
    return len(kernel.outputs)<=8 and current_eligible(kernel,schedule)

def graph(shape,count):
    x=input_tensor('x',shape);exponent=input_tensor('exponent',())
    value=(-(x**exponent)).exp()
    outputs=[]
    for i in range(count):
        outputs.append(value)
        value=value*.97+.001
    return Kernel('many_outputs',tuple(outputs))

class ManyOutputTests(unittest.TestCase):
    def test_groups_bound_register_retention_not_total_results(self):
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        schedule=Schedule(matrix_engine='sve',tile=(1,32,1),output_layout='strided')
        for count in (8,9,12,17,33):
            for shape in ((0,19),(3,19),(2,3,33)):
                kernel=graph(shape,count)
                self.assertTrue(current_eligible(kernel,schedule))
                self.assertTrue(all(len(g)<=8 for g in output_groups(kernel.outputs,{})))
                program=lower_sve(kernel,schedule,target)
                self.assertEqual(program.workspace_bytes,0)
                self.assertFalse(program.preparations)
                for emitter in (VectorCEmitter,VectorLLVMEmitter):emitter().emit(program)

    def test_existing_small_graphs_keep_sources(self):
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        schedule=Schedule(matrix_engine='sve',tile=(1,32,1),output_layout='strided')
        for count in (1,4,8):
            kernel=graph((7,19),count)
            current=lower_sve(kernel,schedule,target)
            with patch('aks.sve_affine_reads.eligible',previous_eligible):
                old=lower_sve(kernel,schedule,target)
            for emitter in (VectorCEmitter,VectorLLVMEmitter):
                self.assertEqual(emitter().emit(current),emitter().emit(old))

    def test_large_effectful_graph_does_not_enter_affine_path(self):
        from aks.assertions import after,assertion
        from aks.ir import as_tensor
        kernel=graph((3,19),12)
        token=assertion(as_tensor(0,'i32'),as_tensor(True,'bool'),'many-output-check','test')
        effectful=Kernel('many_effects',tuple(after(token,v) for v in kernel.outputs))
        self.assertFalse(current_eligible(effectful,Schedule(matrix_engine='sve')))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm worker')
class NativeManyOutputTests(unittest.TestCase):
    def test_many_results_replay_and_live_exponent(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'many-results')
        for count in (9,17,33):
            kernel=graph((3,19),count)
            for backend in ('c','llvm'):
                plan=compiler.plan(kernel,backend=backend,target=Target.host())
                schedule=replace(Schedule(**plan['schedule']),output_layout='strided')
                with patch('aks.sve_affine_reads.eligible',previous_eligible):
                    old=compiler.build(kernel,backend=backend,schedule=schedule)
                current=compiler.build(kernel,backend=backend,schedule=schedule)
                self.assertEqual(current.workspace_bytes,0)
                storage=np.full((count,3,39),-13579.,dtype='f4')
                x=np.linspace(.5,2,3*95,dtype='f4').reshape(3,95)[:,::5][:,::-1]
                exponent=np.array(.75,dtype='f4')
                outputs=list(storage[:,:,1::2][:,:,::-1])
                call=current.prepare(x=x,exponent=exponent,outputs=outputs)
                for value in (.75,1.25):
                    exponent[...]=value
                    reference=old(x=x,exponent=exponent)
                    call()
                    for got,want in zip(outputs,reference):np.testing.assert_array_equal(got.view('u4'),want.view('u4'))
                    np.testing.assert_array_equal(storage[:,:,::2],-13579.)
