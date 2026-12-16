import unittest

from aks import Buffer, Tile, constant_table, kernel, load_block, program_id, store_block
from aks.grid_context import grid_scope
from aks.logical_product_reuse import repeated_product
from aks.source_memory import buffer_input


def carried_mix(q: Buffer, field: Buffer, weights: Buffer, output: Buffer,
                query_rows=Tile('q', 1), key_rows=Tile('weights', 1, 'reduction'),
                row_initial=False, row_update=False):
    batch = program_id(1)
    row = program_id(0) * query_rows
    rank, width = field.shape[1], field.shape[2]
    state = load_block(field, (batch, 0, 0), (1, rank, width)).reshape(rank, width).cast('f32')
    if row_initial:
        state = state + row.cast('f32')
    delta = constant_table((0.125,)).reshape(())
    result = constant_table((0.0,)).broadcast_to((query_rows, width))
    for block in range((weights.extent(1) + key_rows - 1) // key_rows):
        first = block * key_rows
        keys = load_block(weights, (batch, first, 0), (1, key_rows, rank)).reshape(key_rows, rank)
        coeff = load_block(q, (batch, row, first), (1, query_rows, key_rows)).reshape(query_rows, key_rows)
        projected = keys @ state.cast('bf16')
        result = result + coeff @ (projected * projected).cast('bf16')
        state = state + delta
        if row_update:
            delta = delta + row.cast('f32')
    store_block(output, (batch, row, 0), result.reshape(1, query_rows, width))


class CarriedProductTests(unittest.TestCase):
    def test_initial_and_delayed_row_dependence(self):
        shapes = ((7,35,59), (7,19,23), (7,59,19), (7,35,23))
        args = tuple(buffer_input(name,shape,'f32' if name=='output' else 'bf16')
                     for name,shape in zip(('q','field','weights','output'),shapes))
        for initial,update,expected in ((False,False,True),(True,False,False),(False,True,False)):
            with self.subTest(initial=initial,update=update), grid_scope((2,7)):
                graph=kernel(carried_mix).trace(*args,query_rows=32,key_rows=16,
                                                row_initial=initial,row_update=update)
                self.assertEqual(repeated_product(graph),expected)

    def test_public_planner_examines_a_carried_projection(self):
        from aks import ExecutionResources, TensorType, jit
        from test_auto_schedule import TARGET
        from test_candidate_plan_reuse import compiler

        def launch(meta):
            batches, extent, _ = meta['q'].shape
            tile = meta['query_rows']
            return ((extent+tile-1)//tile,batches)

        shapes=((15,83,139),(15,61,53),(15,139,61),(15,83,53))
        types=tuple(TensorType(shape,dtype) for shape,dtype in
                    zip(shapes,('bf16','bf16','bf16','f32')))
        with jit(carried_mix,backend='c',compiler=compiler(),
                 resources=ExecutionResources(TARGET,32,768<<10)) as fn:
            fn[launch]._bind_for_grid(types,{},artifact=True)
            self.assertEqual(fn._logical_cost_report['reason'],'avoid-repeated-projection')
            self.assertEqual(fn._logical_cost_report['selected'],{'query_rows':83,'key_rows':139})
