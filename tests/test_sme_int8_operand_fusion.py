"""INT8 producers pack directly, retaining rounding and scale-boundary padding."""
from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, block_scaled_matmul, input_tensor, plan_composition, select
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from test_auto_schedule import TARGET, offline_compiler


def case(shape=(33,65,17), side='both', mode='nearest_even', block_k=None):
    m,n,k = shape
    dtype = 'i8' if mode=='integer' else 'f32'
    a = input_tensor('a',(m,k),dtype if side in ('left','both') else 'i8')
    b = input_tensor('b',(k,n),dtype if side in ('right','both') else 'i8')
    x,y = input_tensor('x',(k,),dtype),input_tensor('y',(n,),dtype)
    def producer(value,bias):
        if mode=='integer':
            value = (value+bias)*3
            return ((value << 1) ^ (value >> 3)) // (bias & 3)
        value = value+bias
        return select(value>0,value,value*.25).cast('i8',rounding=mode,saturate=True)
    left = producer(a,x) if side in ('left','both') else a
    right = producer(b,y) if side in ('right','both') else b
    if block_k is None:
        result = left@right
    else:
        sa = input_tensor('sa',((m+15)//16,(k+block_k-1)//block_k))
        sb = input_tensor('sb',((k+block_k-1)//block_k,(n+15)//16))
        result = block_scaled_matmul(left,right,sa,sb,block=(16,16,block_k))
    kernel = Kernel('int8_operand_'+side,result)
    rng = np.random.default_rng(137)
    values = {}
    for node in kernel.inputs:
        name = node.attr('name')
        if name in ('sa','sb'):
            values[name] = rng.integers(-4,5,node.shape).astype('f4')*.125
        elif node.dtype.value=='i8':
            values[name] = rng.integers(-128,128,node.shape,dtype='i1')
        else:
            values[name] = rng.integers(-400,400,node.shape).astype('f4')*.5
    return kernel,values


def config(**options):
    return Schedule(matrix_engine='sme',tile=(16,32,32),output_layout='strided',**options)


def edge_case(mode):
    a = input_tensor('a',(17,9),'i32' if mode=='mixed' else 'f32')
    b = input_tensor('b',(9,19),'i8')
    if mode=='mixed':
        x = input_tensor('x',(9,),'u8')
        mask = input_tensor('mask',(17,1),'bool')
        scalar = input_tensor('scalar',(),'bool')
        denominator = x.cast('i32')-1
        left = select(mask ^ scalar,a//denominator,a%denominator).cast('i8')
        values = dict(a=np.resize(np.array([-2147483648,2147483647,-128,-1,0,127],dtype='i4'),(17,9)),
            x=np.array([0,1,2,255,128,7,8,0,1],dtype='u1'),
            mask=(np.arange(17)%2==0).reshape(17,1),scalar=np.array(True))
    else:
        left = a.cast('i8',rounding=mode,saturate=True)
        values = dict(a=np.resize(np.array([np.nan,np.inf,-np.inf,-128.5,127.5,-2.5,-1.5,.5,1.5],dtype='f4'),(17,9)))
    values['b'] = np.resize(np.array([-128,-1,0,1,127],dtype='i1'),(9,19))
    return Kernel('int8_edges',left@b),values


def plan(kernel,compiler,target,backend,*,previous=False,matrix=None):
    with (patch('aks.sme_operand_fusion.computed_int8_operand',return_value=False) if previous else nullcontext()):
        return plan_composition(kernel,compiler=compiler,target=target,backend=backend,workers=2,
            matrix_schedule=matrix or config(),
            vector_schedule=Schedule(matrix_engine='sve',tile=(1,32,1),output_layout='strided'))


class Int8OperandFusionTests(unittest.TestCase):
    def test_mixed_integer_and_nonfinite_sources(self):
        import llvmlite.binding as llvm
        for mode in ('mixed','nearest_even','trunc','floor','ceil'):
            kernel,_ = edge_case(mode)
            program = lower_sme(kernel,config(),TARGET)
            ArmCEmitter().emit(program)
            llvm.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_sources_rounding_scales_tails_and_vector_lengths(self):
        import llvmlite.binding as llvm
        for mode in ('nearest_even','trunc','floor','ceil','integer'):
            for block_k in (None,3,7,8,32):
                for shape in ((33,65,17),(1,1,1),(0,65,17),(33,0,17),(33,65,0)):
                    kernel,_ = case(shape,mode=mode,block_k=block_k)
                    for bits in (128,384,512,1024):
                        program = lower_sme(kernel,config(),replace(TARGET,sve_bits=bits))
                        validate_preparations(program)
                        ArmCEmitter().emit(program)
                        llvm.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_composition_removes_private_intermediates(self):
        for block_k in (None,7):
            for side in ('left','right','both'):
                for options in ({},{'packed_layout':'tile-interleaved'}, {'panel_rows':32},
                        {'panel_columns':64}, {'threads':2,'task_rows':16,'shared_packing':True},
                        {'k_pipeline':True,'outline_tiles':True}):
                    if block_k and 'panel_rows' in options:
                        continue
                    kernel,_ = case(side=side,block_k=block_k)
                    matrix = config(**options)
                    before = plan(kernel,offline_compiler(),TARGET,'llvm',previous=True,matrix=matrix)
                    after = plan(kernel,offline_compiler(),TARGET,'llvm',matrix=matrix)
                    self.assertEqual(len(after.stages),1,(side,block_k,options))
                    self.assertGreater(len(before.stages),1)
                    self.assertLess(after.workspace_bytes,before.workspace_bytes)

    def test_private_boundary_and_direct_rhs_fallback(self):
        for block_k in (None,7):
            kernel,_ = case(block_k=block_k)
            dot = kernel.outputs[0]
            result = plan(Kernel('public',(dot,dot.args[0])),offline_compiler(),TARGET,'c')
            self.assertGreater(len(result.stages),1)
            with self.assertRaisesRegex(NotImplementedError,'direct_rhs requires'):
                plan(kernel,offline_compiler(),TARGET,'c',matrix=config(direct_rhs=True))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','scheduled SME execution required')
class NativeInt8OperandFusionTests(unittest.TestCase):
    def test_mixed_integer_and_nonfinite(self):
        from aks.runtime import Compiler
        from aks.target import Target
        backend = os.environ['AKS_INT8_OPERAND_BACKEND']
        compiler,target = Compiler(),Target.host()
        for mode in ('mixed','nearest_even','trunc','floor','ceil'):
            kernel,values = edge_case(mode)
            values = {n:v[...,::-1] if v.ndim else v for n,v in values.items()}
            call = compiler.build(kernel,schedule=config(),target=target,backend=backend).prepare(**values)
            with np.errstate(all='ignore'):
                expected = kernel.interpret(**values)[0]
            np.testing.assert_array_equal(call()[0],expected)

    def test_packed_bytes_and_rounding(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from aks.sme_integer import SMEInt8Lowerer
        backend = os.environ['AKS_INT8_OPERAND_BACKEND']
        compiler,target = Compiler(),Target.host()
        for mode in ('nearest_even','trunc','floor','ceil','integer'):
            for block_k in (None,3,7,8,32):
                kernel,values = case(mode=mode,block_k=block_k)
                values = {n:v[...,::-1] for n,v in values.items()}
                lowerer = SMEInt8Lowerer(kernel,config(),target)
                call = compiler.build(kernel,schedule=config(),target=target,backend=backend).prepare(**values)
                call.workspace.fill(0xA5)
                actual = call()[0]
                with np.errstate(all='ignore'):
                    np.testing.assert_array_equal(actual,kernel.interpret(**values)[0])
                for axis,base in ((0,0),(1,lowerer.b_base)):
                    operand = lowerer.dot.args[axis]
                    sub = Kernel('operand',operand)
                    with np.errstate(all='ignore'):
                        value = sub.interpret(**{n.attr('name'):values[n.attr('name')] for n in sub.inputs})[0]
                    expected = np.zeros(((operand.shape[axis]+lowerer.lanes-1)//lowerer.lanes,
                        lowerer.groups,lowerer.lanes,4),dtype='i1')
                    for outer in range(operand.shape[axis]):
                        for k in range(lowerer.k):
                            group,term = divmod(k,4)
                            if block_k:
                                scale,local = divmod(k,block_k)
                                group = scale*lowerer.groups_per_scale+local//4
                                term = local%4
                            expected[outer//lowerer.lanes,group,outer%lowerer.lanes,term] = (
                                value[outer,k] if axis==0 else value[k,outer])
                    raw = call.workspace.view('u1')
                    np.testing.assert_array_equal(raw[base:base+expected.nbytes],expected.view('u1').ravel())

    def test_replay_schedules_guards_and_export(self):
        from aks import ProgramBundle,export_program
        from aks.group_tuning import _binaries
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        backend = os.environ['AKS_INT8_OPERAND_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'int8-operand'
        root.mkdir(parents=True)
        compiler,records = Compiler(),[]
        with NativePool(2,compiler=compiler,placement='single-numa') as pool:
            for block_k in (None,7):
                for side in ('left','right','both'):
                    variants = [((33,65,17),{}),((1,1,1),{}),((33,65,0),{}),
                        ((0,65,17),{}),((33,0,17),{}),
                        ((65,65,17),{'threads':2,'task_rows':32,'shared_packing':True}),
                        ((33,65,33),{'k_pipeline':True,'outline_tiles':True}),
                        ((33,129,17),{'panel_columns':64,'packed_layout':'tile-interleaved'}),
                        ((65,65,17),{'packed_layout':'tile-interleaved'} if block_k else {'panel_rows':32})]
                    variants += [((33,65,33),{'pair_scale_groups':True})] if block_k else [
                        ((33,129,65),{'cache_block':(32,128,64)})]
                    for index,(shape,options) in enumerate(variants):
                        kernel,values = case(shape,side,mode='integer' if index%2 else 'nearest_even',block_k=block_k)
                        values = {n:v[...,::-1] for n,v in values.items()}
                        result = plan(kernel,compiler,pool.target,backend,matrix=config(**options))
                        self.assertEqual(len(result.stages),1)
                        executable = result.build(compiler,pool=pool)
                        guard = guarded_empty(kernel.outputs[0].shape,'f4' if block_k else 'i4')
                        output = guard.array[...,::-1]
                        workspace = guarded_empty((executable.workspace_bytes,),'u1')
                        call = executable.prepare(**values,outputs=(output,),workspace=workspace.array,
                            buffer_checks='native',dispatch='native')
                        def check():
                            with np.errstate(all='ignore'):
                                expected = kernel.interpret(**values)[0]
                            np.testing.assert_array_equal(output,expected)
                            guard.check();workspace.check()
                        for _ in range(2):
                            values['a'][...] = -values['a']
                            workspace.array.fill(0xA5)
                            call();check()
                        if index in (0,5):
                            bindings = dict(values,out=output)
                            directory = export_program(call.graph,root/(str(block_k)+'-'+side+'-'+str(index)),bindings=bindings)
                            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                                with ProgramBundle(directory).prepare(bindings,pool=pool) as loaded:
                                    values['a'][...] = 1
                                    loaded();check()
                        records.append(dict(block_k=block_k,side=side,shape=shape,options=options,backend=backend,
                            workspace_bytes=executable.workspace_bytes,binaries=_binaries(executable.executable)))
                        (root/'partial.json').write_text(json.dumps(records,indent=2)+'\n')
        (root/'report.json').write_text(json.dumps(dict(status='passed',records=records),indent=2)+'\n')
