"""Read sharing across grid programs for straight-line matrix expressions."""
import unittest

from aks import Buffer, Kernel, input_tensor, kernel, load, load_block, program_id, store_block
from aks.grid_context import grid_scope
from aks.grid_shared_packing import lower, plan
from aks.source_memory import buffer_input
from test_auto_schedule import TARGET
from test_region_sme_packed import schedule_for


def projection(x: Buffer, state_weight: Buffer, out: Buffer, iteration, mode):
    first = program_id(0) * 16
    lhs = load_block(x, (first, 0), (16, 32))
    rhs = load_block(state_weight, (0, 0), (32, 32))
    result = lhs @ rhs
    if mode == 'mutable':
        store_block(state_weight, (0, 0), rhs)
    if mode == 'indexed':
        result = result + load(state_weight, iteration).cast('f32')
    if mode == 'branch':
        if iteration > 0:
            result = result * .5
    store_block(out, (first, 0), result)


def graph(grid, mode='plain'):
    with grid_scope(grid):
        return kernel(projection).trace(buffer_input('x', (grid[0]*16,32), 'bf16'),
            buffer_input('state_weight', (32,32), 'bf16'), buffer_input('out', (grid[0]*16,32)),
            input_tensor('iteration', (), 'i32'), mode=mode)


class RootGridPackingTests(unittest.TestCase):
    def test_shared_rhs_uses_same_ids_after_serialization_and_lowering(self):
        grid = (9,)
        source = graph(grid)
        for value in (source, Kernel.from_json(source.to_json())):
            stages = lower(value, schedule_for('bf16'), TARGET, grid)
            self.assertIsNotNone(stages)
            read, = stages.reads
            self.assertEqual((read.layout.axis, read.axes, read.trips, read.iteration), (1, (), 1, False))
            self.assertIn('state_weight', [n.attr('name') for n in read.inputs])
            work = stages.resources(2)
            self.assertEqual(work['unshared_packed_bytes'], 9*work['prepared_packed_bytes'])

    def test_no_reuse_and_unproved_accesses_keep_original_execution(self):
        self.assertFalse(plan(graph((1,)), (1,)))
        for mode in ('mutable', 'indexed', 'branch'):
            with self.subTest(mode=mode):
                self.assertFalse(plan(graph((9,), mode), (9,)))
