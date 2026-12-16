"""Active-lane range proofs must not leak across coordinate-changing views."""
from dataclasses import replace
import unittest

from aks import arange, input_tensor
from aks.block_memory import block_coordinates
from aks.ir import as_tensor
from aks.masked_bounds import in_bounds
from aks.source_memory import buffer_input


class MaskedBoundsTests(unittest.TestCase):
    def test_proven_grid_and_loop_domains(self):
        from aks.grid_intervals import Bounds
        row = input_tensor('row', (), 'i32')
        iteration = input_tensor('iteration', (), 'i32')
        lane = arange(16)
        index = row * 64 + iteration * 16 + lane
        active = as_tensor(True, 'bool')
        known = {row: Bounds(0, 7), iteration: Bounds(0, 3)}
        self.assertFalse(in_bounds(index, active, 512))
        self.assertTrue(in_bounds(index, active, 512, bindings=known))
        self.assertFalse(in_bounds(index, active, 511, bindings=known))
        self.assertFalse(in_bounds(index, active, 512, bindings={**known, row: Bounds(-1, 7)}))
        self.assertFalse(in_bounds(index, active, 512, bindings={**known, row: Bounds(0, 2**31)}))
        self.assertFalse(in_bounds(index, active, 512, bindings={**known, row: Bounds(7, 0)}))
        self.assertFalse(in_bounds(row * 2147483647, active, 512, bindings=known))
        self.assertTrue(in_bounds(row, row < 6, 6, bindings={row: Bounds(0, 7)}))
        self.assertFalse(in_bounds(row, row < 6, 6, bindings={row: Bounds(-1, 7)}))

    def test_rectangular_dynamic_offsets_and_flat_masks(self):
        for shape, block in (((5, 23), (3, 19)), ((8, 67, 64), (1, 32, 64))):
            buffer = buffer_input('a', shape)
            offsets = tuple(input_tensor('offset'+str(i), (), 'i32') for i in range(len(shape)))
            index, mask = block_coordinates(buffer, offsets, block)
            from math import prod
            self.assertTrue(in_bounds(index, mask, prod(shape)))
        index = input_tensor('indices', (17,), 'i32')
        self.assertTrue(in_bounds(index, (index >= 0) & (index < 23), 23))
        self.assertFalse(in_bounds(index, (index >= 0) | (index < 23), 23))
        self.assertFalse(in_bounds(index, index < 23, 23))
        self.assertFalse(in_bounds(index, index >= 0, 23))

    def test_views_do_not_reuse_different_lane_facts(self):
        index = input_tensor('indices', (17, 17), 'i32')
        mask = (index >= 0) & (index < 23)
        self.assertFalse(in_bounds(index.T, mask, 23))
        vector = input_tensor('vector', (17,), 'i32')
        mask = (vector >= 0) & (vector < 23)
        self.assertFalse(in_bounds(vector.reshape(17, 1), mask.broadcast_to(17, 17), 23))
        self.assertTrue(in_bounds(vector.broadcast_to(17, 17), mask.broadcast_to(17, 17), 23))
        self.assertTrue(in_bounds(arange(17).reshape(17, 1), as_tensor(True, 'bool'), 23))

    def test_arithmetic_overflow_and_unrelated_conditions(self):
        index = input_tensor('indices', (17,), 'i32')
        mask = (index >= 0) & (index < 23)
        self.assertTrue(in_bounds(index*2+1, mask, 46))
        self.assertFalse(in_bounds(index*2+1, mask, 45))
        self.assertFalse(in_bounds(index*2147483647, mask, 46))
        self.assertFalse(in_bounds(index-1, mask, 23))
        other = input_tensor('other', (17,), 'i32')
        self.assertFalse(in_bounds(other, mask, 23))
        self.assertFalse(in_bounds(index, mask, 0))
        self.assertFalse(in_bounds(index, mask, 2147483648))

    def test_lowering_keeps_descriptor_and_origin_checks(self):
        from aks.atomic_memory import _walk, ATOMIC_ALIGNMENT_STATUS, ATOMIC_LAYOUT_STATUS
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        from aks.reference_memory import validate_instruction
        from test_sve_reference import rectangle, program
        graph = rectangle.trace(buffer_input('buffer', (5, 23)),
            input_tensor('row', (), 'i32'), input_tensor('column', (), 'i32'))
        lowered = program(graph)
        reads = [i for i in _walk(lowered.body) if i.op == 'reference_vector_read']
        self.assertTrue(reads)
        self.assertTrue(all(i.attrs.get('in_bounds') for i in reads))
        c = VectorCEmitter().emit(lowered)
        llvm = VectorLLVMEmitter().emit(lowered)
        for status in (ATOMIC_ALIGNMENT_STATUS, ATOMIC_LAYOUT_STATUS):
            self.assertIn(str(status), c)
            self.assertIn(str(status), llvm)
        for read in reads:
            self.assertIn(read.args[3].name+' >= 0', c)
            with self.assertRaises(ValueError):
                validate_instruction(replace(read, attrs={**read.attrs, 'in_bounds': 1}))

    def test_proofs_against_interpreted_integer_expressions(self):
        import numpy as np
        from aks import Kernel
        x = input_tensor('x', (7, 7), 'i32')
        y = input_tensor('y', (7, 7), 'i32')
        expressions = (x, x+1, x*2+1, x-1, x.T, x.reshape(49).reshape(7, 7),
                       x+y, x*2147483647, x % 23)
        masks = ((x >= 0) & (x < 23), (x >= 1) & (x <= 23),
                 (x >= 0) & (x < 11) & (y >= 0) & (y < 11),
                 (x >= 0) | (x < 23), x.eq(0), (x < 23).T & (x >= 0))
        rng = np.random.default_rng(20261024)
        samples = [rng.integers(-40, 40, (7, 7), dtype='i4') for _ in range(12)]
        samples.append(np.resize(np.array([-2147483648, -1, 0, 1, 22, 23, 2147483647], 'i4'), (7, 7)))
        proved = 0
        for expression in expressions:
            for mask in masks:
                if not in_bounds(expression, mask, 23):
                    continue
                proved += 1
                graph = Kernel('masked_range_reference', (expression, mask))
                for index, sample in enumerate(samples):
                    values = {'x': sample, 'y': samples[(index+1) % len(samples)]}
                    with np.errstate(over='ignore'):
                        actual, active = graph.interpret(**{n.attr('name'): values[n.attr('name')] for n in graph.inputs})
                    self.assertTrue(np.all((actual[active] >= 0) & (actual[active] < 23)))
        self.assertGreater(proved, 5)

    def test_immutable_operator_codegen_is_unchanged(self):
        from unittest.mock import patch
        from aks import Kernel, Schedule
        from aks.arm import lower_sve, lower_sme
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from test_auto_schedule import TARGET
        x = input_tensor('x', (17, 33))
        a = input_tensor('a', (17, 33), 'bf16')
        b = input_tensor('b', (33, 65), 'bf16')
        for graph, lower, schedule in (
                (Kernel('pure', (x*.1).exp()+x.sum(1, keepdims=True)), lower_sve,
                 Schedule(matrix_engine='sve', tile=(1, 16, 1))),
                (Kernel('matrix', a@b), lower_sme,
                 Schedule(matrix_engine='sme', bf16_mode='sme-standard'))):
            with patch('aks.masked_bounds.in_bounds', return_value=False):
                before = lower(graph, schedule, TARGET)
            after = lower(graph, schedule, TARGET)
            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                self.assertEqual(emitter().emit(before), emitter().emit(after))


if __name__ == '__main__':
    unittest.main()
