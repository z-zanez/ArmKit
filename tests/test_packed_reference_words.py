"""Adjacent public BF16 terms may fill one packed SME word per load."""
from unittest.mock import patch
import unittest

from aks import Buffer, Schedule, input_tensor, kernel, load_block, store_block
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.atomic_memory import _walk
from aks.source_memory import buffer_input
from test_auto_schedule import TARGET
from test_narrow_reference_gather import product


def previous():
    return patch('aks.packed_reference_words.plan', return_value=None)


def shifted(a: Buffer, b: Buffer, out: Buffer, count, row, column):
    for i in range(count):
        left = load_block(a, (row, column), a.shape)
        right = load_block(b, (0, 0), b.shape)
        store_block(out, (0, 0), left @ right)


class PackedReferenceWordTests(unittest.TestCase):
    def test_paired_buffer_extent_contract(self):
        from aks.reference_memory import validate_program
        from test_packed_reference_words_runtime import pair_program
        for count in (2,2**30):
            self.assertTrue(validate_program(pair_program(1,count)))
        for count in (1,2**30+1):
            with self.assertRaises(ValueError):
                validate_program(pair_program(1,count))

    def test_paired_instruction_contract(self):
        from dataclasses import replace
        from aks.lowering import Instruction, Value
        from aks.reference_memory import validate_instruction
        good=Instruction('reference_vector_read',Value('value','vi32'),
            (Value('mask','vpred'),Value('index','vi32'),Value('fallback','vi32')),
            {'input':0,'storage':'bf16','packed_pair':True})
        self.assertEqual(validate_instruction(good),'bf16')
        self.assertEqual(validate_instruction(replace(good,attrs={**good.attrs,'storage':'f16'})),'f16')
        for attrs in ({'input':0,'storage':'f32','packed_pair':True},
                      {'input':0,'storage':'bf16','packed_pair':1},
                      {'input':0,'storage':'bf16','packed_pair':True,'contiguous':True}):
            with self.assertRaises((TypeError,ValueError)):
                validate_instruction(replace(good,attrs=attrs))
        with self.assertRaises(TypeError):
            validate_instruction(replace(good,result=Value('bad','vf32')))

    def test_adjacent_terms_and_incompatible_controls(self):
        from llvmlite import binding
        for dtype in ('bf16','f16','i8'):
            for transposed in (False,True):
                graph = kernel(product).trace(buffer_input('a',(17,33),dtype),
                    buffer_input('b',(19,33) if transposed else (33,19),dtype),
                    buffer_input('out',(17,19),'i32' if dtype=='i8' else 'f32'),
                    input_tensor('count',(),'i32'),input_tensor('offset',(),'i32'),transpose=transposed)
                schedule = Schedule(matrix_engine='sme',tile=(16,32,32),workspace_reuse=True,
                    bf16_mode='sme-standard' if dtype=='bf16' else 'strict')
                with previous(): old=lower_sme(graph,schedule,TARGET)
                new=lower_sme(graph,schedule,TARGET)
                pairs=[i for i in _walk(new.body) if i.attrs.get('packed_pair') or i.attrs.get('packed_word')]
                with self.subTest(dtype=dtype,transposed=transposed):
                    if dtype in ('bf16','f16','i8'):
                        self.assertTrue(pairs)
                    else:
                        self.assertEqual(ArmLLVMEmitter().emit(old),ArmLLVMEmitter().emit(new))
                    self.assertEqual(old.workspace_bytes,new.workspace_bytes)
                    ArmCEmitter().emit(new)
                    binding.parse_assembly(ArmLLVMEmitter().emit(new)).verify()

    def test_variable_column_mask_keeps_separate_reads(self):
        graph=kernel(shifted).trace(buffer_input('a',(17,33),'bf16'),buffer_input('b',(33,19),'bf16'),
            buffer_input('out',(17,19)),input_tensor('count',(),'i32'),
            input_tensor('row',(),'i32'),input_tensor('column',(),'i32'))
        schedule=Schedule(matrix_engine='sme',tile=(16,32,32),bf16_mode='sme-standard',workspace_reuse=True)
        with previous(): old=lower_sme(graph,schedule,TARGET)
        new=lower_sme(graph,schedule,TARGET)
        left_slot = next(i for i, value in enumerate(graph.inputs) if value.attr('name') == 'a')
        def left_reads(program):
            return [i.attrs for i in _walk(program.body)
                    if i.op == 'reference_vector_read' and i.attrs['input'] == left_slot]
        reads = left_reads(new)
        self.assertTrue(reads)
        self.assertFalse(any(read.get('packed_pair') for read in reads))
        self.assertEqual(reads, left_reads(old))
