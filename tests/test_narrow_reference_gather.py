"""Checked public half reads can use signed INT32 byte displacements."""
from unittest.mock import patch
import unittest

from aks import Buffer, load_block, store_block
from aks.atomic_memory import AtomicBuffer
from aks.lowering import Instruction
from aks.reference_codegen import _checked_half_gather


def previous():
    return patch('aks.reference_codegen._checked_half_gather', side_effect=lambda ins, access: ins)


def product(a: Buffer, b: Buffer, out: Buffer, count, offset, transpose=False, overwrite=False):
    for i in range(count):
        left = load_block(a, (offset, 0), a.shape)
        right = load_block(b, (0, 0), b.shape)
        if overwrite:
            store_block(a, (0, 0), 0, block_shape=a.shape)
        store_block(out, (0, 0), left @ (right.T if transpose else right))


class NarrowReferenceGatherTests(unittest.TestCase):
    def test_byte_displacement_boundary(self):
        ins = Instruction('reference_vector_read', attrs={'storage': 'bf16', 'input': 0})
        for dtype in ('f16', 'bf16', 'f32', 'i8'):
            for count in (0, 17, 2**30, 2**30+1, 2**31-1):
                selected = _checked_half_gather(ins, AtomicBuffer(dtype, count, True, False))
                self.assertEqual(bool(selected.attrs.get('byte_offsets_i32')),
                                 dtype in ('f16', 'bf16') and 0 < count <= 2**30)

    def test_half_ir_and_unchanged_c_and_other_types(self):
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        from llvmlite import binding
        from test_sve_reference import graph, program
        for dtype in ('f16', 'bf16', 'f32', 'i32', 'i8'):
            lowered = program(graph(dtype))
            with previous():
                old_llvm = VectorLLVMEmitter().emit(lowered)
                old_c = VectorCEmitter().emit(lowered)
            llvm = VectorLLVMEmitter().emit(lowered)
            self.assertEqual(old_c, VectorCEmitter().emit(lowered))
            if dtype in ('f16', 'bf16'):
                self.assertNotEqual(old_llvm, llvm)
                self.assertIn('llvm.aarch64.sve.ld1.gather.sxtw.index.nxv4i16', llvm)
            else:
                self.assertEqual(old_llvm, llvm)
            binding.parse_assembly(llvm).verify()
