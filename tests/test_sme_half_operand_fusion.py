"""Typed producer-to-packing fusion retains every logical half conversion."""
from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, plan_composition
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from test_auto_schedule import TARGET, offline_compiler


def case(dtype='f16', shape=(33,65,17), side='both', rounded=False, normalized=False):
    m,n,k = shape
    source = dtype if rounded else 'f32'
    a = input_tensor('a', (m,k), source if side in ('left','both') else dtype)
    b = input_tensor('b', (k,n), source if side in ('right','both') else dtype)
    x, y = input_tensor('x',(k,),source), input_tensor('y',(n,),source)
    left, right = a,b
    if side in ('left','both'):
        value = a+x
        left = (value*.5 if rounded else value.tanh()).cast(dtype)
    if side in ('right','both'):
        value = b+y
        right = (value*.75 if rounded else value.tanh()).cast(dtype)
    result = left@right
    if normalized:
        p = (result-result.max(1,keepdims=True)).exp()
        result = p/p.sum(1,keepdims=True)
    kernel = Kernel('half_operand_'+dtype+'_'+side,result)
    rng = np.random.default_rng(864)
    values = {n.attr('name'):rng.uniform(-.25,.25,n.shape).astype(n.dtype.numpy_name) for n in kernel.inputs}
    return kernel,values


def config(dtype, **options):
    return Schedule(matrix_engine='sme',tile=(16,64,32),output_layout='strided',
        bf16_mode='sme-standard' if dtype=='bf16' else 'strict',**options)


def plan(kernel,compiler,target,backend,*,dtype='f16',previous=False,matrix=None):
    with (patch('aks.sme_operand_fusion.computed_half_operand',return_value=False) if previous else nullcontext()):
        return plan_composition(kernel,compiler=compiler,target=target,backend=backend,workers=2,
            matrix_schedule=matrix or config(dtype),
            vector_schedule=Schedule(matrix_engine='sve',tile=(1,32,1),output_layout='strided'))


class HalfOperandFusionTests(unittest.TestCase):
    def test_sources_tails_vector_lengths_and_preparations(self):
        import llvmlite.binding as llvm
        for dtype in ('f16','bf16'):
            for shape in ((33,65,17),(1,1,1),(0,65,17),(33,0,17),(33,65,0)):
                for rounded in (False,True):
                    kernel,_ = case(dtype,shape,rounded=rounded)
                    for target in (TARGET,replace(TARGET,sve_bits=128),replace(TARGET,sve_bits=384),
                                   replace(TARGET,sve_bits=1024)):
                        program = lower_sme(kernel,config(dtype),target)
                        validate_preparations(program)
                        ArmCEmitter().emit(program)
                        llvm.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_composition_modes_and_no_intermediate(self):
        for dtype in ('f16','bf16'):
            for side in ('left','right','both'):
                for options in ({},{'k_pipeline':True,'outline_tiles':True},
                        {'packed_layout':'tile-interleaved'}, {'panel_columns':64}, {'panel_rows':32},
                        {'cache_block':(32,128,64)}, {'threads':2,'task_rows':16,'shared_packing':True}):
                    kernel,_ = case(dtype,side=side,rounded=True)
                    matrix = config(dtype,**options)
                    before = plan(kernel,offline_compiler(),TARGET,'llvm',dtype=dtype,previous=True,matrix=matrix)
                    after = plan(kernel,offline_compiler(),TARGET,'llvm',dtype=dtype,matrix=matrix)
                    self.assertEqual(len(after.stages),1)
                    self.assertGreater(len(before.stages),1)
                    self.assertLess(after.workspace_bytes,before.workspace_bytes)

    def test_numerical_consent_and_private_boundaries(self):
        from aks.sme_operand_fusion import computed_half_operand
        for dtype in ('f16','bf16'):
            kernel,_ = case(dtype)
            product = kernel.outputs[0]
            node = product.args[0]
            self.assertTrue(computed_half_operand(node))
            self.assertFalse(computed_half_operand(input_tensor('raw',(33,17),dtype)))
            for output in ((product,node), (product,node.cast('f32').sum(1))):
                result = plan(Kernel('fanout',output),offline_compiler(),TARGET,'c',dtype=dtype)
                self.assertGreater(len(result.stages),1)
            result = plan(kernel,offline_compiler(),TARGET,'c',dtype=dtype,matrix=config(dtype,direct_rhs=True))
            self.assertGreater(len(result.stages),1)
        with self.assertRaises(ValueError):
            lower_sme(case('bf16')[0],config('f16'),TARGET)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','scheduled SME execution required')
class NativeHalfOperandFusionTests(unittest.TestCase):
    def test_packed_bits(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from aks.sme_integer import SMEFloat16Lowerer, SMEBFloat16Lowerer
        backend = os.environ['AKS_HALF_OPERAND_BACKEND']
        compiler,target = Compiler(),Target.host()
        for dtype,lowerer in (('f16',SMEFloat16Lowerer),('bf16',SMEBFloat16Lowerer)):
            for rounded in (False,True):
                kernel,values = case(dtype,rounded=rounded)
                values = {n:v[...,::-1] for n,v in values.items()}
                current = lowerer(kernel,config(dtype),target)
                executable = compiler.build(kernel,schedule=config(dtype),target=target,backend=backend)
                call = executable.prepare(**values)
                call.workspace.fill(0xA5)
                call()
                for axis,base in ((0,0),(1,current.b_base)):
                    operand = current.dot.args[axis]
                    sub = Kernel('operand',operand)
                    value = sub.interpret(**{n.attr('name'):values[n.attr('name')] for n in sub.inputs})[0]
                    expected = np.zeros(((operand.shape[axis]+current.lanes-1)//current.lanes,
                        current.groups,current.lanes,2),dtype='u2')
                    for outer in range(operand.shape[axis]):
                        for k in range(current.k):
                            bits = value.view('u2')[outer,k] if axis==0 else value.view('u2')[k,outer]
                            expected[outer//current.lanes,k//2,outer%current.lanes,k%2] = bits
                    raw = call.workspace.view('u1')
                    np.testing.assert_array_equal(raw[base:base+expected.nbytes].view('u2'),expected.ravel())

    def test_replay_schedules_guards_and_export(self):
        from aks import ProgramBundle,export_program
        from aks.group_tuning import _binaries
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        backend = os.environ['AKS_HALF_OPERAND_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'half-operand'
        root.mkdir(parents=True)
        compiler,records = Compiler(),[]
        with NativePool(2,compiler=compiler,placement='single-numa') as pool:
            for dtype in ('f16','bf16'):
                for side in ('left','right','both'):
                    variants = [((33,65,17),{}),((1,1,1),{}),((33,65,0),{}),
                        ((0,65,17),{}),((33,0,17),{}),
                        ((65,65,17),{'threads':2,'task_rows':32,'shared_packing':True}),
                        ((33,65,33),{'k_pipeline':True,'outline_tiles':True}),
                        ((33,129,17),{'panel_columns':64,'packed_layout':'tile-interleaved'}),
                        ((65,65,17),{'panel_rows':32}),((33,129,65),{'cache_block':(32,128,64)})]
                    for index,(shape,options) in enumerate(variants):
                        kernel,values = case(dtype,shape,side,rounded=index%2==1,normalized=index==6)
                        values = {n:v[...,::-1] for n,v in values.items()}
                        result = plan(kernel,compiler,pool.target,backend,dtype=dtype,matrix=config(dtype,**options))
                        self.assertEqual(len(result.stages),1)
                        executable = result.build(compiler,pool=pool)
                        guard = guarded_empty(kernel.outputs[0].shape,'f4')
                        output = guard.array[...,::-1]
                        workspace = guarded_empty((executable.workspace_bytes,),'u1')
                        call = executable.prepare(**values,outputs=(output,),workspace=workspace.array,
                            buffer_checks='native',dispatch='native')
                        def check():
                            with np.errstate(all='ignore'):
                                expected = kernel.interpret(**values)[0]
                            np.testing.assert_allclose(output,expected,rtol=4e-3 if dtype=='bf16' else 6e-4,
                                                       atol=4e-4,equal_nan=True)
                            guard.check();workspace.check()
                        for _ in range(2):
                            values['a'][...] = -values['a']
                            workspace.array.fill(0xA5)
                            call();check()
                        if index in (0,5):
                            bindings = dict(values,out=output)
                            directory = export_program(call.graph,root/(dtype+'-'+side+'-'+str(index)),bindings=bindings)
                            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                                with ProgramBundle(directory).prepare(bindings,pool=pool) as loaded:
                                    values['a'][...,::11] = np.nan
                                    loaded();check()
                        records.append(dict(dtype=dtype,side=side,shape=shape,options=options,backend=backend,
                            workspace_bytes=executable.workspace_bytes,binaries=_binaries(executable.executable)))
                        (root/'partial.json').write_text(json.dumps(records,indent=2)+'\n')
        (root/'report.json').write_text(json.dumps(dict(status='passed',records=records),indent=2)+'\n')
