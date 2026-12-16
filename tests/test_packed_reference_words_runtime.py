"""Raw paired BF16 reads preserve every payload and checked ABI behavior."""
import ctypes
import os
import unittest

import numpy as np
from aks import Kernel, Schedule, input_tensor
from aks.atomic_memory import ATOMIC_ALIGNMENT_STATUS, ATOMIC_BOUNDS_STATUS, ATOMIC_LAYOUT_STATUS
from aks.ir import as_tensor
from aks.lowering import Instruction, LoopProgram
from aks.source_memory import buffer_input, memory_operation
from aks.sve_reduction import SVEReductionLowerer
from test_atomic_memory import host_function
from test_auto_schedule import TARGET


def pair_program(width, count, dtype='bf16'):
    buffer=buffer_input('buffer',(count,),dtype)
    indices=input_tensor('indices',(width,),'i32')
    mask=input_tensor('mask',(width,),'bool')
    read=memory_operation(as_tensor(0,'i32'),buffer,indices,operation='read',mask=mask)
    graph=Kernel('paired_read_probe',read.cast('i32',rounding='trunc',saturate=True))
    schedule=Schedule(matrix_engine='sve',tile=(1,16,1))
    l=SVEReductionLowerer(graph,schedule,TARGET)
    body,inner=[],[]
    chunk=l.value('i64')
    offset=l.binary(inner,'mul',chunk,l.const(inner,16))
    count_value=l.binary(inner,'sub',l.const(inner,width),offset)
    pg=l.emit(inner,'arm_predicate','vpred',count_value)
    index=l.vector_expression(indices,(offset,),0,pg,inner,{})
    masked=l.vector_expression(mask,(offset,),0,pg,inner,{})
    masked=l.emit(inner,'arm_logical_and','vpred',pg,pg,masked)
    active=l.emit(inner,'arm_any','bool',masked)
    zero=l.emit(inner,'arm_splat_i32','vi32',l.const(inner,0,'i32'))
    loaded,result=l.value('vi32'),l.value('vi32')
    access=Instruction('reference_vector_read',loaded,(masked,index,zero),
                       {'input':l.inputs[buffer],'storage':dtype,'packed_pair':True})
    inner.append(Instruction('if_value',result,(active,loaded,zero),body=[access]))
    inner.append(Instruction('arm_store_i32',args=(pg,offset,result),attrs={'output':0}))
    body.append(Instruction('for',attrs={'iv':chunk,'extent':(width+15)//16},body=inner))
    return LoopProgram(graph,schedule,body,l.stride_count)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class PackedReferenceWordRuntimeTests(unittest.TestCase):
    def invocation(self,program,arrays):
        nodes=program.kernel.inputs
        pointers=(ctypes.c_void_p*len(nodes))(*(arrays[n.attr('name')].ctypes.data for n in nodes))
        values=[stride//array.itemsize for node in nodes for array in (arrays[node.attr('name')],)
                for stride in array.strides]
        strides=(ctypes.c_int64*len(values))(*values)
        out=np.zeros(program.kernel.outputs[0].shape,'i4')
        outputs=(ctypes.c_void_p*1)(out.ctypes.data)
        return pointers,outputs,strides,out

    def test_all_half_payloads_and_unaligned_word_addresses(self):
        for backend in ('llvm','c'):
            program=pair_program(65536,65537)
            backing=np.arange(65538,dtype='u2')
            arrays=dict(buffer=backing[1:],indices=np.arange(65536,dtype='i4'),
                        mask=np.ones(65536,bool))
            pointers,outputs,strides,out=self.invocation(program,arrays)
            with host_function(program,backend) as function:
                for mask in (np.ones(65536,bool),np.arange(65536)%3!=0):
                    arrays['mask'][:]=mask
                    arrays['indices'][:]=np.arange(65536,dtype='i4')
                    arrays['indices'][~mask]=np.iinfo('i4').min
                    expected=np.zeros(65536,'u4')
                    valid=np.flatnonzero(mask)
                    expected[valid]=arrays['buffer'][valid].astype('u4')|(arrays['buffer'][valid+1].astype('u4')<<16)
                    self.assertEqual(function(pointers,outputs,strides,None),0)
                    np.testing.assert_array_equal(out.view('u4'),expected)

    def test_pair_bounds_descriptor_priority_and_inactive_access(self):
        program=pair_program(17,23)
        arrays=dict(buffer=np.arange(23,dtype='u2'),indices=np.zeros(17,'i4'),mask=np.ones(17,bool))
        nodes=program.kernel.inputs
        slot=next(i for i,n in enumerate(nodes) if n.attr('name')=='buffer')
        stride_slot=sum(len(n.shape) for n in nodes[:slot])
        for backend in ('llvm','c'):
            pointers,outputs,strides,out=self.invocation(program,arrays)
            with host_function(program,backend) as function:
                def run(): return function(pointers,outputs,strides,None)
                arrays['indices'].fill(0)
                arrays['mask'].fill(True)
                for index in (-1,22,23,2147483647,-2147483648):
                    arrays['indices'][0]=index
                    self.assertEqual(run(),ATOMIC_BOUNDS_STATUS)
                pointers[slot]=None
                arrays['indices'][0]=22
                self.assertEqual(run(),ATOMIC_ALIGNMENT_STATUS)
                arrays['indices'][0]=23
                self.assertEqual(run(),ATOMIC_BOUNDS_STATUS)
                arrays['mask'].fill(False)
                self.assertEqual(run(),0)
                np.testing.assert_array_equal(out,0)
                arrays['mask'].fill(True)
                arrays['indices'].fill(0)
                pointers[slot]=arrays['buffer'].ctypes.data+1
                self.assertEqual(run(),ATOMIC_ALIGNMENT_STATUS)
                pointers[slot]=arrays['buffer'].ctypes.data
                strides[stride_slot]=2
                self.assertEqual(run(),ATOMIC_LAYOUT_STATUS)


class FP16ReferenceWordRuntimeTests(PackedReferenceWordRuntimeTests):
    def setUp(self):
        from unittest.mock import patch
        original=pair_program
        replacement=patch(__name__+'.pair_program',side_effect=lambda width,count:original(width,count,'f16'))
        replacement.start()
        self.addCleanup(replacement.stop)
