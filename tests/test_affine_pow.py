"""Power expressions share the ordinary pointwise geometry and direct reads."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel,Schedule,Target,input_tensor
from aks.access_analysis import AccessAnalysis
from aks.arm import lower_sve,_lower_pointwise_reads as current_reads
from aks.arm_codegen import VectorCEmitter,VectorLLVMEmitter
from aks.partition import partition
from aks.sve_affine_reads import eligible

def previous_reads(lowerer_type,kernel,schedule,target,**kwargs):
    if any(node.op=='pow' for node in kernel.nodes):
        lowerer=lowerer_type(kernel,schedule,target)
        lowerer.block_plan=kwargs.get('block_plan')
        return lowerer.lower()
    return current_reads(lowerer_type,kernel,schedule,target,**kwargs)

def graph(shape):
    x=input_tensor('x',shape)
    scale=input_tensor('scale',shape)
    exponent=input_tensor('exponent',(1,shape[-1]))
    value=(-(x**exponent)*scale).exp()
    square=value*value
    fourth=square*square
    return Kernel('affine_power_chain',(value,square,fourth,fourth*fourth))

class AffinePowTests(unittest.TestCase):
    def test_normal_power_geometry_has_no_scratch(self):
        from test_auto_schedule import offline_compiler
        from aks.auto_schedule import _default_schedule
        for bits in (128,256,512,2048):
            target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=bits)
            for shape in ((0,19),(3,19),(2,3,33)):
                kernel=graph(shape)
                self.assertIsNotNone(AccessAnalysis().reads(kernel.outputs[-1]))
                schedule=_default_schedule(kernel,compiler=offline_compiler(),target=target,backend='llvm',allow_host_queries=False)
                schedule=replace(schedule,output_layout='strided')
                self.assertTrue(eligible(kernel,schedule))
                program=lower_sve(kernel,schedule,target)
                self.assertEqual(program.workspace_bytes,0)
                self.assertFalse(program.preparations)
                for emitter in (VectorCEmitter,VectorLLVMEmitter):emitter().emit(program)

    def test_unproved_reshape_and_effects_keep_general_lowering(self):
        from aks.assertions import after,assertion
        from aks.ir import as_tensor
        x=input_tensor('x',(3,35));power=x**1.25
        token=assertion(as_tensor(0,'i32'),as_tensor(True,'bool'),'pow-check','test')
        schedule=Schedule(matrix_engine='sve',tile=(1,16,1))
        for output in (power.reshape((5,21)),after(token,power)):
            self.assertFalse(eligible(Kernel('unproved',output),schedule))

    def test_partition_preserves_broadcast_axes(self):
        x=input_tensor('x',(11,19));row=input_tensor('row',(11,1));column=input_tensor('column',(1,19))
        kernel=Kernel('partition_power',(x**row,x**column))
        arrays={'x':np.linspace(.5,2,209,dtype='f4').reshape(11,19),
                'row':np.linspace(.25,2,11,dtype='f4').reshape(11,1),
                'column':np.linspace(.1,3,19,dtype='f4').reshape(1,19)}
        plan=partition(kernel,Schedule(threads=2,task_rows=3))
        pieces=[[],[]]
        for task in plan.tasks:
            for dest,value in zip(pieces,task.kernel.interpret(**task.bind(arrays))):dest.append(value)
        for got,want in zip(pieces,kernel.interpret(**arrays)):
            np.testing.assert_array_equal(np.concatenate(got).view('u4'),want.view('u4'))

    def test_half_inputs_and_scalar_exponent(self):
        x=input_tensor('x',(3,19),'f16');exponent=input_tensor('exponent',())
        kernel=Kernel('half_power',x.cast('f32')**exponent)
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        program=lower_sve(kernel,Schedule(matrix_engine='sve',tile=(1,16,1)),target)
        self.assertEqual(program.workspace_bytes,0)
        for emitter in (VectorCEmitter,VectorLLVMEmitter):emitter().emit(program)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm worker')
class NativeAffinePowTests(unittest.TestCase):
    def test_general_power_fallbacks(self):
        from unittest.mock import patch
        from aks.runtime import Compiler
        from aks.assertions import after,assertion
        from aks.ir import as_tensor
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'power-fallbacks')
        x=input_tensor('x',(3,35));exponent=input_tensor('exponent',())
        power=x**exponent
        token=assertion(as_tensor(0,'i32'),as_tensor(True,'bool'),'power-check','test')
        for output in (power.reshape((5,21)),after(token,power),power.sum(1)):
            kernel=Kernel('power_fallback',output)
            for backend in ('c','llvm'):
                planned=compiler.plan(kernel,backend=backend,target=Target.host())
                schedule=replace(Schedule(**planned['schedule']),output_layout='strided')
                with patch('aks.arm._lower_pointwise_reads',previous_reads):
                    old=compiler.build(kernel,backend=backend,schedule=schedule)
                current=compiler.build(kernel,backend=backend,schedule=schedule)
                suffix='.c' if backend=='c' else '.ll'
                self.assertEqual(Path(old.library).with_suffix(suffix).read_bytes(),
                                 Path(current.library).with_suffix(suffix).read_bytes())
                for values in (np.linspace(.125,3,105,dtype='f4').reshape(3,35),
                               np.linspace(.125,3,525,dtype='f4').reshape(3,175)[:,::5][:,::-1]):
                    arrays=dict(x=values,exponent=np.array(1.25,dtype='f4'))
                    for got,want in zip(current(**arrays),old(**arrays)):
                        np.testing.assert_array_equal(got.view('u4'),want.view('u4'))

    def test_parallel_power_and_live_scalar_bindings(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'parallel-power')
        x=input_tensor('x',(11,19));exponent=input_tensor('exponent',())
        power=x**exponent
        kernel=Kernel('parallel_power',(power,(-power).exp()))
        values=np.linspace(.125,3,209,dtype='f4').reshape(11,19)[:,::-1]
        scalar=np.array(.75,dtype='f4')
        with NativePool(2,compiler=compiler) as pool:
            for backend in ('c','llvm'):
                for policy in ('static','dynamic','caller'):
                    schedule=Schedule(threads=2,task_rows=3,task_policy=policy,
                        matrix_engine='sve',tile=(1,pool.target.sve_bits//16,1))
                    exe=compiler.build(kernel,backend=backend,pool=pool,schedule=schedule)
                    for prepare in (exe.prepare,exe.prepare_launch):
                        call=prepare(x=values,exponent=scalar)
                        for exponent_value in (.75,1.25):
                            scalar[...]=exponent_value
                            expected=kernel.interpret(x=values,exponent=scalar)
                            for got,want in zip(call(),expected):
                                np.testing.assert_allclose(got,want,rtol=1e-6,atol=1e-7)
                    self.assertEqual(exe.metadata['kind'],'parallel-task-plan')
