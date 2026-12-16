"""Cost of tiled products with grid-dependent trip counts, without an LX2 host."""
import unittest

from aks import ExecutionResources, TensorType, jit
from aks.coordinate_panels import coordinate_fmas
from aks.grid_context import grid_scope
from examples.source_block_attention import attention
from test_auto_schedule import offline_compiler
from test_fp32_stream_policy import TARGET


class CoordinatePanelTests(unittest.TestCase):
    def test_count_full_products_and_skip_uniform_grids(self):
        nq, nk, width = 129, 161, 32
        row, key, heads = 32, 64, 3
        types = tuple(TensorType((heads, n, width), 'f32') for n in (nq, nk, nk, nq))
        grid = ((nq + row - 1) // row, heads)
        with jit(attention, compiler=offline_compiler(), resources=ExecutionResources(TARGET, 32, 768 << 10)) as fn:
            for causal in (False, True):
                bound, _, _ = fn._bind(types, dict(query_rows=row, key_rows=key, causal=causal,
                                                    probability_dtype='f32'), type_specs=True)
                with grid_scope(grid):
                    graph, _ = fn._trace_bound(bound)
                visited = sum(min((nk+key-1)//key, ((i+1)*row+key-1)//key) for i in range(grid[0]))
                self.assertEqual(coordinate_fmas(graph, grid),
                                 visited * heads * 2 * row * key * width if causal else None)
