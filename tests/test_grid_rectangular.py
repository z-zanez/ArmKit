"""Tail masks must establish disjointness without hiding ordinary hazards."""
import itertools
import unittest
from unittest.mock import patch
import numpy as np
from aks import Buffer, arange, kernel, load_block, program_id, store, store_block
from aks.grid_context import grid_scope
from aks.grid_memory import _prove, prove_grid_shape
from aks.source_memory import buffer_input
from examples.source_block_attention import attention


@kernel
def rectangles(buffer: Buffer, rows, columns, shift=0):
    offsets = (program_id(1), program_id(0) * rows, 0)
    values = load_block(buffer, (program_id(1), program_id(0) * rows + shift, 0), (1, rows, columns))
    store_block(buffer, offsets, values)


@kernel
def unmasked(buffer: Buffer, rows, columns):
    row = program_id(0) * rows + arange(rows).reshape(rows, 1)
    index = (program_id(1) * buffer.shape[1] + row) * columns + arange(columns)
    store(buffer, index, index)


class RectangularTests(unittest.TestCase):
    def test_large_attention_shape_without_enumeration(self):
        for heads, length, dimension in ((56, 100006, 128), (17, 100003, 64), (3, 17, 128)):
            grid = ((length + 31) // 32, heads)
            with grid_scope(grid):
                graph = kernel(attention).trace(*(buffer_input(name, (heads, length, dimension), dtype)
                    for name, dtype in (('q', 'bf16'), ('k', 'bf16'), ('v', 'bf16'), ('output', 'f32'))), query_rows=32, key_rows=64)
            with patch('numpy.ndindex', side_effect=AssertionError('coordinate enumeration')):
                self.assertEqual(prove_grid_shape(graph, grid), 'symbolic')

    def test_masked_certificates_against_exact_hazards(self):
        count = 0
        for heads, length, block, width in itertools.product((2, 3), (3, 5, 9), (2, 4), (1, 3)):
            grid = ((length + block - 1) // block, heads)
            with grid_scope(grid):
                graph = rectangles.trace(buffer_input('buffer', (heads, length, width), 'i32'), block, width)
            with patch('numpy.ndindex', side_effect=AssertionError('coordinate enumeration')):
                self.assertEqual(prove_grid_shape(graph, grid), 'symbolic')
            ids = ({f'_aks_grid_id_{axis}': np.asarray(index, 'i4') for axis, index in enumerate(position)}
                   for position in np.ndindex(grid))
            _prove(graph, ids, 1000000, compact=False)
            count += 1
        print('PASS exhaustive rectangles', count, flush=True)

    def test_cross_tile_reads_and_unmasked_tail_rejected(self):
        grid = (3, 2)
        for source, extra in ((rectangles, (4, 3, 1)), (rectangles, (4, 3, -1)), (unmasked, (4, 3))):
            with grid_scope(grid):
                graph = source.trace(buffer_input('buffer', (2, 9, 3), 'i32'), *extra)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                prove_grid_shape(graph, grid)


if __name__ == '__main__':
    unittest.main()
