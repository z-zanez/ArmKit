import unittest

from aks import Buffer, ExecutionResources, TensorType, Tile, constant_table, jit, load_block, program_id, store_block
from aks.logical_matrix_panel import balanced_panel
from test_auto_schedule import TARGET
from test_candidate_plan_reuse import compiler


def project(x: Buffer, u: Buffer, v: Buffer, out: Buffer,
            rows=Tile('x', 1), depth=Tile('u', 1, 'reduction'), nonlinear=False):
    group = program_id(1)
    first = program_id(0) * rows
    width = x.shape[2]
    xrows = load_block(x, (group, first, 0), (1, rows, width)).reshape(rows, width)
    total = constant_table((0.0,)).broadcast_to((rows, width))
    for i in range((u.extent(1) + depth - 1) // depth):
        left = load_block(u, (group, i * depth, 0), (1, depth, width)).reshape(depth, width)
        right = load_block(v, (group, i * depth, 0), (1, depth, width)).reshape(depth, width)
        partial = xrows @ left.T
        if nonlinear:
            partial = partial * partial
        total = total + partial @ right
    store_block(out, (group, first, 0), total.reshape(1, rows, width))


class BalancedMatrixPanelTests(unittest.TestCase):
    def test_worker_budget_and_grid(self):
        self.assertEqual(balanced_panel(245, 207, 32, 224, (8, 8), 32, 16), (64, 112))
        for grid, workers in (((8, 8), 64), ((7, 8), 32), ((8, 5), 32), ((8, 1), 1)):
            self.assertIsNone(balanced_panel(245, 207, 32, 224, grid, workers, 16))

    def test_public_defaults_and_explicit_overrides(self):
        def grid(meta):
            groups, count, _ = meta['x'].shape
            size = meta['rows']
            return ((count + size - 1) // size, groups)

        types = tuple(TensorType((8, extent, 64), 'f32') for extent in (245, 207, 207, 245))
        for backend in ('c', 'llvm'):
            with self.subTest(backend=backend), jit(project, backend=backend, compiler=compiler(),
                    resources=ExecutionResources(TARGET, 32, 768 << 10)) as fn:
                entry = fn[grid]
                entry._bind_for_grid(types, {}, artifact=True)
                self.assertEqual(fn._logical_cost_report['reason'], 'balanced-matrix-intermediate')
                self.assertEqual(fn._logical_cost_report['selected'], dict(rows=64, depth=112))
                _, _, schema = entry._bind_for_grid(types, dict(rows=32, depth=128), artifact=True)
                self.assertEqual(dict(schema)['rows'], ('int', 32))
                self.assertEqual(dict(schema)['depth'], ('int', 128))
                entry._bind_for_grid(types, dict(nonlinear=True), artifact=True)
                self.assertNotEqual(fn._logical_cost_report['reason'], 'balanced-matrix-intermediate')

    def test_grid_change_reconsiders_a_previously_rejected_panel(self):
        permit = [False]

        def grid(meta):
            groups, count, _ = meta['x'].shape
            size = meta['rows']
            extra = int(size > 32 and not permit[0])
            return ((count + size - 1) // size + extra, groups)

        types = tuple(TensorType((8, extent, 64), 'f32') for extent in (245, 207, 207, 245))
        with jit(project, backend='c', compiler=compiler(),
                 resources=ExecutionResources(TARGET, 32, 768 << 10)) as fn:
            entry = fn[grid]
            entry._bind_for_grid(types, {}, artifact=True)
            self.assertNotEqual(fn._logical_cost_report['reason'], 'balanced-matrix-intermediate')
            permit[0] = True
            entry._bind_for_grid(types, {}, artifact=True)
            self.assertEqual(fn._logical_cost_report['reason'], 'balanced-matrix-intermediate')
