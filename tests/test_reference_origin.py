"""Prefix predicates justify a contiguous read origin after existing checks."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, arange, input_tensor, kernel, load
from aks.access_analysis import IndexIncrementAnalysis
from aks.atomic_memory import _walk
from aks.ir import as_tensor
from aks.masked_bounds import prefix_mask
from aks.reference_memory import validate_instruction
from aks.source_memory import buffer_input
from test_atomic_memory import NATIVE
from test_source_memory import SourceMemoryExecutionChecks
from test_sve_reference import program, rectangle


def previous():
    return patch('aks.masked_bounds.prefix_mask', return_value=False)


@kernel
def prefix_read(buffer, origin, limit):
    lane = arange(37)
    return load(buffer, origin+lane, mask=lane < limit)


@kernel
def grouped_prefix_read(buffer, origin, limit):
    lane = arange(65)
    return load(buffer, origin+(lane//16)*32+lane%16, mask=lane < limit)


class ReferenceOriginTests(unittest.TestCase):
    def test_prefix_and_nonprefix_masks(self):
        lane = arange(37)
        limit = input_tensor('limit', (), 'i32')
        analysis = IndexIncrementAnalysis()
        for mask in (lane < limit, lane <= limit, limit > lane, limit >= lane,
                     (lane < limit) & (limit > 0), (lane < 3) | (lane < limit),
                     as_tensor(True, 'bool'), as_tensor(False, 'bool'),
                     (lane < limit).broadcast_to((3,37)),
                     (lane.reshape(37,1) < limit).T):
            self.assertTrue(prefix_mask(mask, len(mask.shape)-1, analysis), mask)
        for mask in (lane > limit, lane.eq(3), (lane % 2).eq(0),
                     input_tensor('mask',(37,),'bool'),
                     lane + limit < 0, lane + 2147483630 < 0):
            self.assertFalse(prefix_mask(mask, 0, analysis), mask)

    def test_wrap_proofs_match_concrete_masks(self):
        lane = arange(37)
        limit = input_tensor('limit', (), 'i32')
        analysis = IndexIncrementAnalysis()
        for start in (-2147483648,-2147483630,-17,0,17,2147483630,2147483647):
            value = lane + start
            for mask in (value < limit, value >= limit, (value < limit) | (lane < 3)):
                if not prefix_mask(mask,0,analysis):
                    continue
                graph = Kernel('mask',mask)
                for bound in (-2147483648,-17,0,17,2147483647):
                    with np.errstate(over='ignore'):
                        result = graph.interpret(limit=np.array(bound,'i4'))[0]
                    self.assertFalse(np.any(np.diff(result.astype('i4')) > 0))

    def test_proven_origin_and_negative_column_control(self):
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        from llvmlite import binding
        for dtype in ('f16','bf16','f32','i32','i8','u8','bool'):
            graph = prefix_read.trace(buffer_input('buffer',(64,),dtype),
                input_tensor('origin',(),'i32'),input_tensor('limit',(),'i32'))
            lowered = program(graph)
            reads = [i for i in _walk(lowered.body) if i.op == 'reference_vector_read']
            self.assertTrue(reads)
            self.assertTrue(all(i.attrs.get('origin_in_bounds') for i in reads))
            with previous(): before = program(graph)
            self.assertEqual(before.workspace_bytes,lowered.workspace_bytes)
            self.assertNotEqual(VectorCEmitter().emit(before),VectorCEmitter().emit(lowered))
            binding.parse_assembly(VectorLLVMEmitter().emit(lowered)).verify()
            value = rectangle.trace(buffer_input('buffer',(5,23),dtype),
                input_tensor('row',(),'i32'),input_tensor('column',(),'i32'))
            self.assertFalse(any(i.attrs.get('origin_in_bounds') for i in _walk(program(value).body)))

    def test_internal_origin_flag_contract(self):
        graph = prefix_read.trace(buffer_input('buffer',(64,),'i32'),
            input_tensor('origin',(),'i32'),input_tensor('limit',(),'i32'))
        read = next(i for i in _walk(program(graph).body) if i.op == 'reference_vector_read')
        validate_instruction(read)
        for attrs in (dict(read.attrs,origin_in_bounds=1),
                      {key:value for key,value in read.attrs.items() if key!='contiguous'}):
            with self.assertRaises(ValueError):
                validate_instruction(replace(read,attrs=attrs))
        validate_instruction(replace(read,op='reference_vector_write',result=None))


@unittest.skipUnless(NATIVE, 'scheduled LX2 execution required')
class ReferenceOriginRuntimeTests(unittest.TestCase):
    program = staticmethod(program)
    check = SourceMemoryExecutionChecks.check

    def test_grouped_contiguity_and_scalar_origin(self):
        graph = grouped_prefix_read.trace(buffer_input('buffer',(256,),'i32'),
            input_tensor('origin',(),'i32'),input_tensor('limit',(),'i32'))
        self.assertTrue(any(i.attrs.get('origin_in_bounds') for i in _walk(program(graph).body)))
        for self.backend in ('llvm','c'):
            for origin,limit in ((0,65),(17,33),(127,1),(-2147483648,0)):
                self.check(graph,dict(buffer=np.arange(256,dtype='i4'),
                    origin=np.array(origin,'i4'),limit=np.array(limit,'i4')))

    def test_proven_origin_keeps_error_order_and_empty_mask(self):
        import ctypes
        from aks.atomic_memory import ATOMIC_ALIGNMENT_STATUS, ATOMIC_BOUNDS_STATUS, ATOMIC_LAYOUT_STATUS
        from test_atomic_memory import host_function
        graph = prefix_read.trace(buffer_input('buffer',(64,),'i32'),
            input_tensor('origin',(),'i32'),input_tensor('limit',(),'i32'))
        lowered = program(graph)
        arrays = dict(buffer=np.arange(64,dtype='i4'), origin=np.array(0,'i4'), limit=np.array(1,'i4'))
        inputs = lowered.kernel.inputs
        pointers = (ctypes.c_void_p * len(inputs))(*(arrays[n.attr('name')].ctypes.data for n in inputs))
        output = np.empty(37,'i4')
        outputs = (ctypes.c_void_p * 1)(output.ctypes.data)
        strides = (ctypes.c_int64 * lowered.stride_count)(*([1] * lowered.stride_count))
        scratch = np.empty((lowered.workspace_bytes+7)//8,'f8')
        slot = next(i for i,n in enumerate(inputs) if n.attr('name') == 'buffer')
        stride_slot = sum(len(n.shape) for n in inputs[:slot])
        for backend in ('llvm','c'):
            with host_function(lowered,backend) as function:
                def run(): return function(pointers,outputs,strides,scratch.ctypes.data)
                for origin in (-2147483648,-1,64,2147483647):
                    arrays['origin'][...] = origin
                    pointers[slot] = None
                    arrays['limit'][...] = 0
                    self.assertEqual(run(),0)
                    np.testing.assert_array_equal(output,np.zeros(37,'i4'))
                    arrays['limit'][...] = 1
                    self.assertEqual(run(),ATOMIC_BOUNDS_STATUS)
                arrays['origin'][...] = 0
                self.assertEqual(run(),ATOMIC_ALIGNMENT_STATUS)
                pointers[slot] = arrays['buffer'].ctypes.data+1
                self.assertEqual(run(),ATOMIC_ALIGNMENT_STATUS)
                pointers[slot] = arrays['buffer'].ctypes.data
                strides[stride_slot] = 2
                self.assertEqual(run(),ATOMIC_LAYOUT_STATUS)
                strides[stride_slot] = 1
                arrays['origin'][...] = 63
                self.assertEqual(run(),0)
                self.assertEqual(output[0],63)
                arrays['limit'][...] = 2
                self.assertEqual(run(),ATOMIC_BOUNDS_STATUS)

    def test_prefix_empty_tail_and_dynamic_origins(self):
        from aks import bfloat16_dtype
        for self.backend in ('llvm','c'):
            for dtype,storage in (('f16','f2'),('bf16',bfloat16_dtype()),('f32','f4'),
                                  ('i32','i4'),('i8','i1'),('u8','u1'),('bool','?')):
                graph = prefix_read.trace(buffer_input('buffer',(64,),dtype),
                    input_tensor('origin',(),'i32'),input_tensor('limit',(),'i32'))
                for origin,limit in ((0,37),(45,19),(63,1),(-3,0),(-2147483648,0),(2147483647,0)):
                    self.check(graph,dict(buffer=(np.arange(64)%7).astype(storage),
                        origin=np.array(origin,'i4'),limit=np.array(limit,'i4')))
