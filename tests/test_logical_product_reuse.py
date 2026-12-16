import unittest

from aks import Buffer, ExecutionResources, TensorType, Tile, jit, constant_table, kernel, load_block, program_id, store_block
from aks.grid_context import grid_scope
from aks.logical_product_reuse import repeated_product
from aks.source_memory import buffer_input
from examples.source_block_attention import attention


def mix(q: Buffer, field: Buffer, weights: Buffer, output: Buffer,
        query_rows=Tile('q', 1), key_rows=Tile('weights', 1, 'reduction'), second_term=False):
    batch = program_id(1)
    row = program_id(0) * query_rows
    rank, width = field.shape[1], field.shape[2]
    right = load_block(field, (batch, 0, 0), (1, rank, width)).reshape(rank, width)
    result = constant_table((0.0,)).broadcast_to((query_rows, width))
    for block in range((weights.extent(1) + key_rows - 1) // key_rows):
        first = block * key_rows
        keys = load_block(weights, (batch, first, 0), (1, key_rows, rank)).reshape(key_rows, rank)
        coefficients = load_block(q, (batch, row, first), (1, query_rows, key_rows)).reshape(query_rows, key_rows)
        generated = keys @ right
        if second_term:
            generated = generated + (keys * keys).cast(right.dtype) @ right
        result = result + coefficients @ (generated * generated).cast(coefficients.dtype)
    store_block(output, (batch, row, 0), result.reshape(1, query_rows, width))


class ProductReuseTests(unittest.TestCase):
    def test_projection_is_shared_across_output_rows(self):
        shapes = ((7, 35, 59), (7, 19, 23), (7, 59, 19), (7, 35, 23))
        names = ('q', 'field', 'weights', 'output')
        for second in (False, True):
            with self.subTest(second=second), grid_scope((2, 7)):
                graph = kernel(mix).trace(*(buffer_input(name, shape, 'f32' if name == 'output' else 'bf16')
                                            for name, shape in zip(names, shapes)),
                                          query_rows=32, key_rows=59, second_term=second)
                self.assertTrue(repeated_product(graph))

    def test_both_attention_products_vary_with_the_query_rows(self):
        for causal in (False, True):
            with self.subTest(causal=causal), grid_scope((2, 7)):
                graph = kernel(attention).trace(*(buffer_input(name, (7, 35, 24),
                    'f32' if name == 'output' else 'bf16') for name in ('q', 'k', 'v', 'output')),
                    query_rows=32, key_rows=35, causal=causal)
                self.assertFalse(repeated_product(graph))

    def test_shared_projection_with_fewer_batches_than_workers(self):
        from test_auto_schedule import TARGET
        from test_candidate_plan_reuse import compiler

        def launch(meta):
            rows = meta['query_rows']
            batches, extent, _ = meta['q'].shape
            return ((extent + rows - 1) // rows, batches)

        batches, rows, keys, rank, width = 15, 83, 139, 61, 53
        shapes = ((batches, rows, keys), (batches, rank, width),
                  (batches, keys, rank), (batches, rows, width))
        for dtype in ('bf16', 'f32'):
            types = tuple(TensorType(shape, dtype) for shape, dtype in
                          zip(shapes, (dtype, dtype, dtype, 'f32')))
            for second in (False, True):
                with jit(mix, backend='c', compiler=compiler(),
                         resources=ExecutionResources(TARGET, 32, 768 << 10)) as fn:
                    fn[launch]._bind_for_grid(types, {'second_term': second}, artifact=True)
                    report = fn._logical_cost_report
                self.assertEqual(report['reason'], 'avoid-repeated-projection')
                self.assertEqual(report['selected'], {'query_rows': rows, 'key_rows': keys})
                evidence = report['candidates'][0]
                self.assertLess(evidence['matrix_upper_after'], evidence['matrix_lower_before'])
