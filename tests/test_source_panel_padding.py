import unittest

from aks.logical_complete_domain import _matrix_panel_work, _padding_savings


def profile(depth, copies=6):
    matrices = [dict(dtype='bf16', shape=shape, invocations=copies)
                for shape in ((32, depth, 48), (32, 55, depth))]
    return dict(matrices=matrices, counts=dict(loop_iterations=copies,
                matrix_fmas=sum(m * n * k * copies for m, n, k in
                                (value['shape'] for value in matrices))))


class SourcePaddingTests(unittest.TestCase):
    def test_outer_product_pair_and_accumulator_panel_rounding(self):
        work = dict(matrices=[dict(shape=(17, 33, 5), invocations=2)])
        self.assertEqual(_matrix_panel_work(work, 16), (36, 22))
        self.assertEqual(_matrix_panel_work(work, 32), (12, 10))

    def test_clear_padding_savings_and_ambiguous_pair_tail(self):
        self.assertIsNotNone(_padding_savings(profile(224), profile(193), 16))
        self.assertIsNone(_padding_savings(profile(128), profile(127), 16))

    def test_changed_grid_work_or_increased_packing_demand(self):
        anchor, exact = profile(192), profile(169)
        self.assertIsNone(_padding_savings(anchor, profile(169, copies=3), 16))
        exact['counts']['memory_read_capacity_bytes'] = 120
        self.assertIsNone(_padding_savings(anchor, exact, 16))

    def test_normal_c_entry_resolves_clear_padding_without_lowered_comparison(self):
        from unittest.mock import patch
        from aks import ExecutionResources, TensorType, jit
        from examples.source_block_attention import attention
        from test_auto_schedule import TARGET
        from test_candidate_plan_reuse import compiler

        def launch(meta):
            rows = meta['query_rows']
            heads, extent, _ = meta['q'].shape
            return ((extent + rows - 1) // rows, heads)

        shapes = ((39,129,48), (39,193,48), (39,193,55), (39,129,55))
        types = tuple(TensorType(shape, dtype) for shape, dtype in
                      zip(shapes, ('bf16', 'bf16', 'bf16', 'f32')))
        with jit(attention, backend='c', compiler=compiler(),
                 resources=ExecutionResources(TARGET, 32, 768 << 10)) as fn, patch(
                'aks.logical_complete_domain._inspect_execution',
                side_effect=AssertionError('clear padding requested physical comparison')):
            fn[launch]._bind_for_grid(types, dict(exp_approximation='nonpositive-table'), artifact=True)
            self.assertIn(fn._logical_cost_report['reason'], ('source-panel-padding', 'source-row-reuse'))
            self.assertEqual(fn._logical_cost_report['selected']['key_rows'], 193)

    def test_row_reuse_detected_from_buffer_shapes(self):
        from aks import ExecutionResources, TensorType, jit
        from examples.source_block_attention import attention
        from test_auto_schedule import TARGET
        from test_candidate_plan_reuse import compiler

        shapes = ((48,143,48), (48,203,48), (48,203,59), (48,143,59))
        types = tuple(TensorType(shape, dtype) for shape, dtype in
                      zip(shapes, ('bf16', 'bf16', 'bf16', 'f32')))
        def launch(meta):
            heads, extent, _ = meta['q'].shape
            rows = meta['query_rows']
            return ((extent + rows - 1) // rows, heads)

        with jit(attention, backend='c', compiler=compiler(),
                 resources=ExecutionResources(TARGET, 32, 768 << 10)) as fn:
            fn[launch]._bind_for_grid(types, dict(exp_approximation='nonpositive-table'), artifact=True)
            report = fn._logical_cost_report
            self.assertEqual(report['reason'], 'source-row-reuse')
            self.assertEqual(report['selected'], dict(query_rows=48, key_rows=203))
            choice = report['candidates'][0]
            self.assertLess(choice['read_capacity_after'], choice['read_capacity_before'])
