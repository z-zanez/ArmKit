"""Checked vector snapshots share source memory ordering and ABI contracts."""
import ctypes
from dataclasses import replace
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor, kernel, load, store, load_block, arange
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.atomic_memory import (ATOMIC_ALIGNMENT_STATUS, ATOMIC_BOUNDS_STATUS,
                              ATOMIC_LAYOUT_STATUS, _walk)
from aks.lowering import Instruction, Value
from aks.reference_memory import validate_instruction, validate_program
from aks.source_memory import buffer_input
from test_atomic_memory import NATIVE, host_function
from test_auto_schedule import TARGET
from test_source_memory import SourceMemoryExecutionChecks


@kernel
def snapshot(buffer, indices, mask, fallback):
    return load(buffer, indices, mask=mask, other=fallback)


@kernel
def snapshots(buffer, indices, mask, values):
    before = load(buffer, indices, mask=mask)
    store(buffer, indices, values, mask=mask)
    return before, load(buffer, indices, mask=mask)


@kernel
def rectangle(buffer, row, column):
    return load_block(buffer, (row, column), (3, 19))


@kernel
def linear_snapshot(buffer, origin, mask):
    return load(buffer, origin + arange(37), mask=mask)


def graph(dtype='f32', shape=(2, 19), size=23):
    return snapshot.trace(buffer_input('buffer', (size,), dtype),
        input_tensor('indices', shape, 'i32'), input_tensor('mask', shape, 'bool'),
        input_tensor('fallback', (), dtype))


def program(value):
    return lower_sve(value, Schedule(matrix_engine='sve', tile=(1, 32, 1)), TARGET)


class VectorReferenceContracts(unittest.TestCase):
    def test_block_reads_select_contiguous_instructions_at_each_vector_length(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for dtype in ('f32', 'i32', 'i8', 'u8', 'bool'):
            value = rectangle.trace(buffer_input('buffer', (5, 23), dtype),
                                    input_tensor('row', (), 'i32'), input_tensor('column', (), 'i32'))
            for bits in (128, 256, 512):
                lowered = lower_sve(value, Schedule(matrix_engine='sve', tile=(1, bits // 32, 1)),
                                    replace(TARGET, sve_bits=bits))
                read = next(i for i in _walk(lowered.body) if i.op == 'reference_vector_read')
                self.assertIs(read.attrs.get('contiguous'), True)
                c = VectorCEmitter().emit(lowered)
                self.assertIn('svld1', c)
                self.assertIn(read.args[3].name + ' >= 0', c)
                llvm = VectorLLVMEmitter().emit(lowered)
                self.assertIn('llvm.masked.load', llvm)
                if dtype in ('i8', 'u8', 'bool'):
                    self.assertIn('sve.ld1.gather.sxtw.nxv4i8', llvm)
                else:
                    self.assertIn('llvm.masked.gather', llvm)
                module = binding.parse_assembly(llvm)
                module.verify()
                self.assertTrue(machine.emit_object(module))

    def test_typed_vector_reads_generate_both_backends(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for dtype in ('f32', 'i32', 'i8', 'u8', 'bool'):
            with self.subTest(dtype=dtype):
                lowered = program(graph(dtype))
                operations = list(_walk(lowered.body))
                self.assertEqual(sum(i.op == 'reference_vector_read' for i in operations), 2)
                self.assertFalse(any(i.attrs.get('contiguous') for i in operations
                                     if i.op == 'reference_vector_read'))
                self.assertFalse(any(i.op == 'reference_read' for i in operations))
                c = VectorCEmitter().emit(lowered)
                self.assertIn('svld1', c)
                self.assertIn('svcmpge_n_u32', c)
                llvm = VectorLLVMEmitter().emit(lowered)
                if dtype in ('i8', 'u8', 'bool'):
                    gathers = [line for line in llvm.splitlines()
                               if 'call ' in line and 'sve.ld1.gather.sxtw.nxv4i8' in line]
                    for read in (i for i in operations if i.op == 'reference_vector_read'):
                        self.assertTrue(any(line.endswith('%' + read.args[1].name + ')')
                                            for line in gathers))
                else:
                    self.assertIn('llvm.masked.gather', llvm)
                module = binding.parse_assembly(llvm)
                module.verify()
                self.assertTrue(machine.emit_object(module))

    def test_broadcast_and_reverse_indices_do_not_claim_contiguous_reads(self):
        for indices in (arange(3).reshape(3, 1), arange(19)[::-1]):
            value = snapshot.trace(buffer_input('buffer', (23,), 'i32'), indices,
                input_tensor('mask', (3, 19), 'bool'), input_tensor('fallback', (), 'i32'))
            reads = [i for i in _walk(program(value).body) if i.op == 'reference_vector_read']
            self.assertEqual(len(reads), 2)
            self.assertTrue(all('contiguous' not in read.attrs for read in reads))

    def test_writes_and_snapshot_order_are_preserved(self):
        value = snapshots.trace(buffer_input('buffer', (23,), 'i32'),
            input_tensor('indices', (19,), 'i32'), input_tensor('mask', (19,), 'bool'),
            input_tensor('values', (19,), 'i32'))
        lowered = program(value)
        effects = [i.op for i in _walk(lowered.body) if i.op.startswith('reference_')]
        self.assertEqual(effects, ['reference_vector_read', 'reference_vector_read',
                                  'reference_write', 'reference_vector_read', 'reference_vector_read'])
        self.assertEqual(list(validate_program(lowered).values())[0].writes, True)

    def test_total_integer_indices_use_checked_vector_path(self):
        @kernel
        def divided(buffer, indices, mask):
            return load(buffer, indices // 2, mask=mask)
        values = []
        for source in (divided,):
            values.append(source.trace(buffer_input('buffer', (23,), 'i32'),
                input_tensor('indices', (19,), 'i32'), input_tensor('mask', (19,), 'bool')))
        for value in values:
            effects = [i.op for i in _walk(program(value).body) if i.op.startswith('reference_')]
            self.assertEqual(effects, ['reference_vector_read', 'reference_vector_read'])

    def test_low_level_validation_rejects_invalid_operands(self):
        good = next(i for i in _walk(program(graph()).body) if i.op == 'reference_vector_read')
        for bad in (replace(good, attrs={'output': 0, 'storage': 'f32'}),
                    replace(good, attrs={'input': 0, 'storage': 'f64'}),
                    replace(good, attrs={'input': 0, 'storage': 'f32', 'contiguous': 1}),
                    replace(good, attrs={'input': 0, 'storage': 'f32', 'contiguous': True}),
                    replace(good, args=good.args[:2]),
                    replace(good, result=Value('wrong', 'i32')),
                    replace(good, args=(Value('pg', 'bool'), *good.args[1:]))):
            with self.assertRaises((TypeError, ValueError)):
                validate_instruction(bad)

    def test_empty_and_scalar_keep_existing_lowering(self):
        for shape in ((), (0,), (2, 0)):
            self.assertFalse(any(i.op == 'reference_vector_read'
                                 for i in _walk(program(graph(shape=shape)).body)))

    def test_large_buffer_cannot_truncate_bounds(self):
        lowered = program(graph(size=2147483648))
        self.assertFalse(any(i.op == 'reference_vector_read' for i in _walk(lowered.body)))


class VectorReferenceExecution:
    check = SourceMemoryExecutionChecks.check
    program = staticmethod(program)

    def test_contiguous_indices_with_non_prefix_masks(self):
        value = linear_snapshot.trace(buffer_input('buffer', (64,), 'i32'),
            input_tensor('origin', (), 'i32'), input_tensor('mask', (37,), 'bool'))
        for origin in (-3, 0, 40, 2147483647, -2147483648):
            indices = np.arange(37, dtype='i8') + origin
            mask = (indices >= 0) & (indices < 64) & (np.arange(37) % 3 != 0)
            with np.errstate(over='ignore'):
                self.check(value, dict(buffer=np.arange(64, dtype='i4'),
                    origin=np.array(origin, 'i4'), mask=mask))

    def test_rectangles_negative_origins_overflow_tails_and_holes(self):
        for dtype, numpy in (('f32', 'f4'), ('i32', 'i4'), ('i8', 'i1'), ('u8', 'u1'), ('bool', '?')):
            value = rectangle.trace(buffer_input('buffer', (5, 23), dtype),
                                    input_tensor('row', (), 'i32'), input_tensor('column', (), 'i32'))
            data = (np.arange(115) % 7).astype(numpy).reshape(5, 23)
            for row, col in ((0, 0), (3, 21), (-1, -3), (0, -3), (0, -18), (5, 0),
                             (0, 2147483647), (0, -2147483648)):
                with np.errstate(over='ignore'):
                    self.check(value, dict(buffer=data.copy(), row=np.array(row, 'i4'), column=np.array(col, 'i4')))

    def test_typed_tail_masks_and_replay(self):
        for dtype, numpy in (('f32', 'f4'), ('i32', 'i4'), ('i8', 'i1'), ('u8', 'u1'), ('bool', '?')):
            data = (np.arange(23) % 7).astype(numpy)
            indices = (np.arange(38).reshape(2, 19) % 27 - 2).astype('i4')
            mask = (indices >= 0) & (indices < 23)
            indices[~mask] = 2147483647
            self.check(graph(dtype), dict(buffer=data, indices=indices, mask=mask,
                                          fallback=np.array(1, numpy)))
            self.check(graph(dtype), dict(buffer=data + np.array(1, numpy), indices=indices,
                                          mask=np.zeros_like(mask), fallback=np.array(0, numpy)))

    def test_duplicate_write_order_and_prior_snapshots(self):
        value = snapshots.trace(buffer_input('buffer', (23,), 'i32'),
            input_tensor('indices', (19,), 'i32'), input_tensor('mask', (19,), 'bool'),
            input_tensor('values', (19,), 'i32'))
        self.check(value, dict(buffer=np.arange(23, dtype='i4'),
            indices=(np.arange(19) % 3).astype('i4'), mask=np.ones(19, bool),
            values=np.arange(19, dtype='i4')))

    def test_vector_abi_bounds_layout_null_and_alignment(self):
        lowered = program(graph('i32', (19,)))
        arrays = dict(buffer=np.arange(23, dtype='i4'), indices=np.zeros(19, 'i4'),
                      mask=np.ones(19, bool), fallback=np.array(7, 'i4'))
        nodes = lowered.kernel.inputs
        pointers = (ctypes.c_void_p * len(nodes))(*(arrays[n.attr('name')].ctypes.data for n in nodes))
        outputs_array = np.empty(19, 'i4')
        outputs = (ctypes.c_void_p * 1)(outputs_array.ctypes.data)
        strides = (ctypes.c_int64 * lowered.stride_count)(*([1] * lowered.stride_count))
        scratch = np.empty((lowered.workspace_bytes + 7) // 8, 'f8')
        slot = next(i for i, n in enumerate(nodes) if n.attr('name') == 'buffer')
        stride_slot = sum(len(n.shape) for n in nodes[:slot])
        with host_function(lowered, self.backend) as function:
            def run(): return function(pointers, outputs, strides, scratch.ctypes.data)
            pointers[slot] = None
            self.assertEqual(run(), ATOMIC_ALIGNMENT_STATUS)
            arrays['mask'][...] = False
            self.assertEqual(run(), 0)
            np.testing.assert_array_equal(outputs_array, np.full(19, 7, 'i4'))
            arrays['mask'][...] = True
            pointers[slot] = arrays['buffer'].ctypes.data + 1
            self.assertEqual(run(), ATOMIC_ALIGNMENT_STATUS)
            pointers[slot] = arrays['buffer'].ctypes.data
            strides[stride_slot] = 2
            self.assertEqual(run(), ATOMIC_LAYOUT_STATUS)
            strides[stride_slot] = 1
            for index in (-1, 23, 2147483647, -2147483648):
                arrays['indices'][18] = index
                self.assertEqual(run(), ATOMIC_BOUNDS_STATUS)


@unittest.skipUnless(NATIVE, 'scheduled SVE execution required')
class VectorReferenceCTests(VectorReferenceExecution, unittest.TestCase):
    backend = 'c'


@unittest.skipUnless(NATIVE, 'scheduled SVE execution required')
class VectorReferenceLLVMTests(VectorReferenceExecution, unittest.TestCase):
    backend = 'llvm'


if __name__ == '__main__':
    unittest.main()
