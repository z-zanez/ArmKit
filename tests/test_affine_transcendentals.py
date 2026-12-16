"""Proven pointwise transcendental reads do not need packed inputs."""
from dataclasses import replace
from pathlib import Path
import os
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel,Schedule,Target,input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter,VectorLLVMEmitter
from aks.sve_affine_reads import eligible

def graph(shape,operation='exp',dtype='f32'):
    x=input_tensor('x',shape,dtype)
    row=input_tensor('row',(*shape[:-1],1))
    value=getattr(x.cast('f32')+row,operation)()
    return Kernel('affine_transcendentals',(value,value*value,value*.25))

class TranscendentalReadTests(unittest.TestCase):
    def test_static_shapes_and_types(self):
        for bits in (128,256,512,2048):
            target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=bits)
            schedule=Schedule(matrix_engine='sve',tile=(1,bits//16,1))
            for shape in ((0,19),(3,19),(2,3,33)):
                for operation in ('exp','log','tanh'):
                    kernel=graph(shape,operation,'f16')
                    self.assertTrue(eligible(kernel,schedule))
                    program=lower_sve(kernel,schedule,target)
                    self.assertEqual(program.workspace_bytes,0)
                    for emitter in (VectorCEmitter,VectorLLVMEmitter):emitter().emit(program)

    def test_unproved_coordinates_keep_fallback(self):
        x=input_tensor('x',(3,35))
        for op in ('exp','log','tanh'):
            kernel=Kernel('unproved_transcendental',getattr(x,op)().reshape((5,21)))
            self.assertFalse(eligible(kernel,Schedule(matrix_engine='sve')))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm worker')
class NativeTranscendentalReadTests(unittest.TestCase):
    def test_special_values_and_live_inputs(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'transcendental-reads')
        pattern=np.array([-np.inf,-100.,-1.,-0.,0.,1.e-30,.25,1.,20.,90.,np.inf,np.nan],dtype='f4')
        for backend in ('c','llvm'):
            for op in ('exp','log','tanh'):
                kernel=graph((3,19),op)
                plan=compiler.plan(kernel,backend=backend,target=Target.host())
                schedule=replace(Schedule(**plan['schedule']),output_layout='strided')
                # These whole-input expressions had no neighborhood or reduction.
                with patch('aks.sve_affine_reads.eligible',return_value=False):
                    old=compiler.build(kernel,backend=backend,schedule=schedule)
                current=compiler.build(kernel,backend=backend,schedule=schedule)
                self.assertEqual(current.workspace_bytes,0)
                backing=np.resize(pattern,(3,95)).copy()
                inputs=dict(x=backing[:,::5][:,::-1],row=np.zeros((3,1),dtype='f4'))
                storage=np.full((3,3,39),-13579.,dtype='f4')
                outputs=list(storage[:,:,1::2][:,:,::-1])
                call=current.prepare(**inputs,outputs=outputs)
                for shift in (0.,.125):
                    inputs['row'][...]=shift
                    expected=old(**inputs)
                    call()
                    for got,want in zip(outputs,expected):
                        np.testing.assert_array_equal(got,want)
                        finite=np.isfinite(want)
                        np.testing.assert_array_equal(got[finite].view('u4'),want[finite].view('u4'))
                    np.testing.assert_array_equal(storage[:,:,::2],-13579.)

    def test_many_neighborhood_results(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'many-neighborhoods')
        x=input_tensor('x',(3,21))
        outputs=tuple(x[:,:19+(i%2)]+x[:,1:20+(i%2)]*float(i+1) for i in range(12))
        kernel=Kernel('many_neighborhoods',outputs)
        for backend in ('c','llvm'):
            plan=compiler.plan(kernel,backend=backend,target=Target.host())
            schedule=replace(Schedule(**plan['schedule']),output_layout='strided')
            with patch('aks.sve_affine_reads.eligible',return_value=False):
                old=compiler.build(kernel,backend=backend,schedule=schedule)
            current=compiler.build(kernel,backend=backend,schedule=schedule)
            self.assertEqual(current.workspace_bytes,0)
            values=np.arange(3*105,dtype='f4').reshape(3,105)[:,::5][:,::-1]
            buffers=[np.full((3,2*v.shape[-1]+1),-13579.,dtype='f4') for v in outputs]
            views=[v[:,1::2][:,::-1] for v in buffers]
            current.prepare(x=values,outputs=views)()
            for got,want in zip(views,old(x=values)):np.testing.assert_array_equal(got.view('u4'),want.view('u4'))
            for buffer in buffers:np.testing.assert_array_equal(buffer[:,::2],-13579.)
