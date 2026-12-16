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


def word_program(width, count):
    dtype='i8'
    buffer=buffer_input('buffer',(count,),dtype)
    indices=input_tensor('indices',(width,),'i32')
    mask=input_tensor('mask',(width,),'bool')
    read=memory_operation(as_tensor(0,'i32'),buffer,indices,operation='read',mask=mask)
    graph=Kernel('paired_read_probe',read.cast('i32'))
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
                       {'input':l.inputs[buffer],'storage':dtype,'packed_word':True})
    inner.append(Instruction('if_value',result,(active,loaded,zero),body=[access]))
    inner.append(Instruction('arm_store_i32',args=(pg,offset,result),attrs={'output':0}))
    body.append(Instruction('for',attrs={'iv':chunk,'extent':(width+15)//16},body=inner))
    return LoopProgram(graph,schedule,body,l.stride_count)



from test_packed_reference_words_runtime import PackedReferenceWordRuntimeTests

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class RawTests(unittest.TestCase):
    def invoke(self,program,arrays):
        return PackedReferenceWordRuntimeTests.invocation(self,program,arrays)

    def test_byte_payloads_unaligned_words_and_masked_indices(self):
        rng=np.random.default_rng(26111111)
        program=word_program(65536,65539)
        for backend in ('c','llvm'):
            with host_function(program,backend) as function:
                for alignment in (0,1,2,3):
                    backing=rng.integers(0,256,65539+alignment,dtype='u1')
                    arrays=dict(buffer=backing[alignment:],indices=np.arange(65536,dtype='i4'),mask=np.ones(65536,bool))
                    pointers,outputs,strides,out=self.invoke(program,arrays)
                    for masked in (False,True):
                        arrays['mask'][:]=np.arange(65536)%3!=0 if masked else True
                        arrays['indices'][:]=np.arange(65536,dtype='i4')
                        arrays['indices'][~arrays['mask']]=np.iinfo('i4').min
                        expected=np.zeros(65536,'u4');valid=np.flatnonzero(arrays['mask'])
                        for j in range(4):
                            expected[valid]|=arrays['buffer'][valid+j].astype('u4')<<(8*j)
                        self.assertEqual(function(pointers,outputs,strides,None),0)
                        np.testing.assert_array_equal(out.view('u4'),expected)

    def test_end_bounds_and_descriptor_priority(self):
        program=word_program(17,23)
        arrays=dict(buffer=np.arange(23,dtype='u1'),indices=np.zeros(17,'i4'),mask=np.ones(17,bool))
        slot=next(i for i,n in enumerate(program.kernel.inputs) if n.attr('name')=='buffer')
        stride_slot=sum(len(n.shape) for n in program.kernel.inputs[:slot])
        for backend in ('c','llvm'):
            pointers,outputs,strides,out=self.invoke(program,arrays)
            with host_function(program,backend) as function:
                def run():return function(pointers,outputs,strides,None)
                arrays['mask'].fill(True);arrays['indices'].fill(0)
                arrays['indices'][0]=19;self.assertEqual(run(),0)
                for index in (-1,20,21,22,23,2147483647,-2147483648):
                    arrays['indices'][0]=index;self.assertEqual(run(),ATOMIC_BOUNDS_STATUS)
                pointers[slot]=None;arrays['indices'][0]=20
                self.assertEqual(run(),ATOMIC_ALIGNMENT_STATUS)
                arrays['indices'][0]=23;self.assertEqual(run(),ATOMIC_BOUNDS_STATUS)
                arrays['mask'].fill(False);self.assertEqual(run(),0);np.testing.assert_array_equal(out,0)
                arrays['mask'].fill(True);arrays['indices'].fill(0)
                pointers[slot]=arrays['buffer'].ctypes.data;strides[stride_slot]=2
                self.assertEqual(run(),ATOMIC_LAYOUT_STATUS)
        print('INT8_WORD_RAW_PASS',flush=True)
