"""Contiguous BF16 words can be transposed without a streaming transition."""
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, Schedule, arange, input_tensor, kernel, load, load_block, store_block
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.atomic_memory import _walk
from aks.source_memory import buffer_input
from test_auto_schedule import TARGET
from test_narrow_reference_gather import product


def previous():
    return patch('aks.sve_packed_reads.plan', return_value=None)


def masked_product(a: Buffer,b: Buffer,out: Buffer,mask,count):
    for i in range(count):
        rows=arange(a.shape[0]).reshape(a.shape[0],1)
        columns=arange(a.shape[1]).reshape(1,a.shape[1])
        left=load(a,rows*a.shape[1]+columns,mask=mask)
        right=load_block(b,(0,0),b.shape)
        store_block(out,(0,0),left@right)


class PackedTransposeTests(unittest.TestCase):
    def test_transpose_network(self):
        from aks.sve_packed_reads import transpose
        class Evaluate:
            def const(self, body, value, dtype): return value
            def emit(self, body, op, dtype, *args, **attrs):
                if op == 'arm_full_predicate': return None
                if op == 'arm_index_i32': return np.arange(lanes)
                if op == 'arm_splat_i32': return np.full(lanes,args[0])
                if op == 'arm_table2_i32': return np.concatenate(args[:2])[args[2]]
                if op == 'arm_zip_i32':
                    both = np.stack(args, axis=1).reshape(-1)
                    return both[attrs['half']*lanes:(attrs['half']+1)*lanes]
                operation = dict(bit_and=np.bitwise_and,bit_or=np.bitwise_or,
                    shift_left=np.left_shift,shift_right=np.right_shift,add=np.add)
                return operation[op.removeprefix('arm_integer_')](*args[1:])
        for lanes in (4,8,16):
            matrix = np.arange(lanes*lanes).reshape(lanes,lanes)
            np.testing.assert_array_equal(transpose(Evaluate(),list(matrix),[]),matrix.T)

    def test_selection_and_both_emitters(self):
        from llvmlite import binding
        for dtype in ('bf16','f16','i8'):
            for m,k,n in ((17,33,19),(32,64,64),(5,15,17)):
                for transposed in (False,True):
                    graph=kernel(product).trace(buffer_input('a',(m,k),dtype),
                        buffer_input('b',(n,k) if transposed else (k,n),dtype),
                        buffer_input('out',(m,n),'i32' if dtype=='i8' else 'f32'),
                        input_tensor('count',(),'i32'),input_tensor('offset',(),'i32'),transpose=transposed)
                    schedule=Schedule(matrix_engine='sme',tile=(16,32,32),workspace_reuse=True,
                        bf16_mode='sme-standard' if dtype=='bf16' else 'strict')
                    for target in (TARGET,replace(TARGET,sve_bits=128),
                            replace(TARGET,sve_bits=128,sme_bits=128),
                            replace(TARGET,sve_bits=256,sme_bits=256),
                            replace(TARGET,features=tuple(f for f in TARGET.features if f!='sve2'))):
                        schedule=replace(schedule,tile=(target.sme_bits//32,target.sme_bits//16,32))
                        if 'sve2' not in target.features:
                            with self.assertRaisesRegex(ValueError,'missing capabilities: sve2'):
                                lower_sme(graph,schedule,target)
                            continue
                        with previous(): old=lower_sme(graph,schedule,target)
                        new=lower_sme(graph,schedule,target)
                        selected=any(i.op=='arm_zip_i32' for i in _walk(new.body))
                        with self.subTest(dtype=dtype,shape=(m,k,n),transpose=transposed,target=target):
                            lanes=target.sve_bits//32
                            self.assertEqual(selected,m>=lanes and k>=(4 if dtype=='i8' else 2)*lanes
                                and target.sve_bits==target.sme_bits and 'sve2' in target.features)
                            self.assertEqual(old.workspace_bytes,new.workspace_bytes)
                            self.assertEqual(sum(i.op=='arm_stream' for i in _walk(old.body)),
                                sum(i.op=='arm_stream' for i in _walk(new.body)))
                            if not selected:
                                self.assertEqual(ArmLLVMEmitter().emit(old),ArmLLVMEmitter().emit(new))
                            ArmCEmitter().emit(new)
                            binding.parse_assembly(ArmLLVMEmitter().emit(new)).verify()

    def test_contiguous_pair_contract(self):
        from aks.lowering import Instruction,Value
        from aks.reference_memory import validate_instruction
        ins=Instruction('reference_vector_read',Value('result','vi32'),
            (Value('pg','vpred'),Value('index','vi32'),Value('zero','vi32'),Value('origin','i64')),
            dict(input=0,storage='bf16',packed_pair=True,contiguous=True,origin_in_bounds=True,in_bounds=True))
        self.assertEqual(validate_instruction(ins),'bf16')
        with self.assertRaises(ValueError):
            validate_instruction(replace(ins,attrs={**ins.attrs,'origin_in_bounds':False}))
        with self.assertRaises(TypeError):
            validate_instruction(replace(ins,args=ins.args[:3]))

    def test_mask_broadcast_and_reduction_dependence(self):
        from llvmlite import binding
        for shape,selected in (((17,1),True),((1,65),False),((17,65),False)):
            graph=kernel(masked_product).trace(buffer_input('a',(17,65),'bf16'),
                buffer_input('b',(65,19),'bf16'),buffer_input('out',(17,19),'f32'),
                input_tensor('mask',shape,'bool'),input_tensor('count',(),'i32'))
            schedule=Schedule(matrix_engine='sme',tile=(16,32,32),bf16_mode='sme-standard',workspace_reuse=True)
            lowered=lower_sme(graph,schedule,TARGET)
            self.assertEqual(any(i.op=='arm_zip_i32' for i in _walk(lowered.body)),selected)
            binding.parse_assembly(ArmLLVMEmitter().emit(lowered)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class PackedTransposeNativeTests(unittest.TestCase):
    def test_broadcast_row_masks(self):
        from aks import bfloat16_dtype,jit
        from aks.runtime import Compiler
        from aks.testing import guarded_copy
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'broadcast-cache')
        rng=np.random.default_rng(1091)
        a=rng.normal(0,.1,(17,65)).astype(bfloat16_dtype())
        b=rng.normal(0,.1,(65,19)).astype(bfloat16_dtype())
        count=np.array(1,'i4')
        mask=guarded_copy(np.ones((17,1),bool))
        for backend in ('llvm','c'):
            with ExitStack() as stack:
                calls,outputs=[],[]
                for enabled in (False,True):
                    out=np.empty((17,19),'f4')
                    with nullcontext() if enabled else previous():
                        entry=stack.enter_context(jit(masked_product,compiler=compiler,backend=backend))
                        call=stack.enter_context(entry.prepare(a,b,out,mask.array,count))
                    calls.append(call)
                    outputs.append(out)
                for active in (np.ones((17,1),bool),(np.arange(17)%3==0).reshape(17,1),np.zeros((17,1),bool)):
                    mask.array[:]=active
                    for call in calls: call()
                    np.testing.assert_array_equal(*outputs)
                    np.testing.assert_allclose(outputs[1],np.where(active,a.astype('f8'),0)@b.astype('f8'),rtol=.005,atol=2e-5)
                    mask.check()

    def test_contiguous_words_preserve_all_payloads(self):
        from aks import Kernel,arange
        from aks.atomic_memory import ATOMIC_ALIGNMENT_STATUS,ATOMIC_LAYOUT_STATUS
        from aks.ir import as_tensor
        from aks.lowering import Instruction,LoopProgram
        from aks.source_memory import memory_operation
        from aks.sve_reduction import SVEReductionLowerer
        from test_atomic_memory import host_function
        from test_packed_reference_words_runtime import PackedReferenceWordRuntimeTests
        width=32768
        buffer=buffer_input('buffer',(65537,),'bf16')
        read=memory_operation(as_tensor(0,'i32'),buffer,arange(width)*2+1,operation='read',mask=True)
        graph=Kernel('contiguous_pair_probe',read.cast('i32',rounding='trunc',saturate=True))
        schedule=Schedule(matrix_engine='sve',tile=(1,16,1))
        lowerer=SVEReductionLowerer(graph,schedule,TARGET)
        chunk=lowerer.value('i64')
        inner=[]
        offset=lowerer.binary(inner,'mul',chunk,lowerer.const(inner,16))
        origin=lowerer.binary(inner,'add',lowerer.binary(inner,'mul',offset,lowerer.const(inner,2)),lowerer.const(inner,1))
        index=lowerer.emit(inner,'arm_index_i32','vi32',lowerer.cast(inner,origin,'i32'),lowerer.const(inner,2,'i32'))
        pg=lowerer.emit(inner,'arm_full_predicate','vpred')
        zero=lowerer.emit(inner,'arm_splat_i32','vi32',lowerer.const(inner,0,'i32'))
        loaded=lowerer.value('vi32')
        inner.append(Instruction('reference_vector_read',loaded,(pg,index,zero,origin),
            dict(input=lowerer.inputs[buffer],storage='bf16',packed_pair=True,contiguous=True,
                 origin_in_bounds=True,in_bounds=True)))
        inner.append(Instruction('arm_store_i32',args=(pg,offset,loaded),attrs={'output':0}))
        program=LoopProgram(graph,schedule,[Instruction('for',attrs={'iv':chunk,'extent':width//16},body=inner)],lowerer.stride_count)
        backing=np.arange(65538,dtype='u2')
        arrays=dict(buffer=backing[1:])
        raw=arrays['buffer']
        wanted=raw[1::2].astype('u4')|(raw[2::2].astype('u4')<<16)
        for backend in ('llvm','c'):
            pointers,outputs,strides,out=PackedReferenceWordRuntimeTests().invocation(program,arrays)
            with host_function(program,backend) as function:
                for shift in (0,1):
                    values=backing[shift:shift+65537]
                    pointers[0]=values.ctypes.data
                    self.assertEqual(function(pointers,outputs,strides,None),0)
                    expected=values[1::2].astype('u4')|(values[2::2].astype('u4')<<16)
                    np.testing.assert_array_equal(out.view('u4'),expected)
                pointers[0]=raw.ctypes.data
                self.assertEqual(function(pointers,outputs,strides,None),0)
                np.testing.assert_array_equal(out.view('u4'),wanted)
                pointers[0]=None
                self.assertEqual(function(pointers,outputs,strides,None),ATOMIC_ALIGNMENT_STATUS)
                pointers[0]=raw.ctypes.data+1
                self.assertEqual(function(pointers,outputs,strides,None),ATOMIC_ALIGNMENT_STATUS)
                pointers[0]=raw.ctypes.data
                strides[0]=2
                self.assertEqual(function(pointers,outputs,strides,None),ATOMIC_LAYOUT_STATUS)
                strides[0]=1
                self.assertEqual(function(pointers,outputs,strides,None),0)
                np.testing.assert_array_equal(out.view('u4'),wanted)

    def test_odd_aligned_inputs_masks_and_overwrite(self):
        from aks import bfloat16_dtype,jit
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'transpose-cache')
        rng=np.random.default_rng(1081)
        for backend in ('llvm','c'):
            for m,k,n in ((17,33,19),(19,63,17),(32,64,32)):
                with ExitStack() as stack:
                    calls,arrays=[],[]
                    original=rng.normal(0,.1,(m,k)).astype(bfloat16_dtype())
                    right=rng.normal(0,.1,(n,k)).astype(bfloat16_dtype())
                    for enabled in (False,True):
                        # Odd total element counts and guard-page placement expose
                        # two-byte alignment and any over-read at the last row.
                        a=guarded_copy(original)
                        b=guarded_copy(right)
                        out=guarded_empty((m,n),'f4')
                        count,offset=np.array(1,'i4'),np.array(0,'i4')
                        with nullcontext() if enabled else previous():
                            entry=stack.enter_context(jit(product,compiler=compiler,backend=backend))
                            call=stack.enter_context(entry.prepare(a.array,b.array,out.array,count,offset,
                                transpose=True,overwrite=True))
                        calls.append(call)
                        arrays.append((a,b,out,count,offset))
                    for start,trips in ((0,1),(-1,1),(3,1),(m+1,1),(0,3)):
                        for call,(a,b,out,count,offset) in zip(calls,arrays):
                            a.array[:]=original
                            count[...],offset[...]=trips,start
                            call()
                            wanted=np.zeros((m,k),'f8')
                            if trips==1:
                                for row in range(m):
                                    if 0<=row+start<m: wanted[row]=original[row+start].astype('f8')
                            np.testing.assert_allclose(out.array,wanted@right.astype('f8').T,rtol=.005,atol=2e-5)
                            np.testing.assert_array_equal(a.array,0)
                            for guarded in (a,b,out): guarded.check()
                        np.testing.assert_array_equal(arrays[0][2].array,arrays[1][2].array)
