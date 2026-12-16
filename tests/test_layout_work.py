"""Layout choices preserve useful work and only reduce repeated expressions."""
from dataclasses import replace
import unittest

from aks import Kernel, Schedule, input_tensor
from aks.compilation_reuse import clone_program
from aks.layout_work import expression_cost, prefer, summarize
from aks.lowering import LoopProgram


def record(repeated, intrinsic=1024, matrices=8192):
    return dict(repeated=repeated, intrinsic={'exp': intrinsic}, matrices={'bf16': matrices})


class LayoutWorkTests(unittest.TestCase):
    def test_normalization_and_strict_work_reduction(self):
        self.assertTrue(prefer(record({'exp': 1024}), record({}, 2048, 16384), (8, 2), (4, 2)))
        self.assertFalse(prefer(record({}), record({}), (8,), (8,)))

    def test_different_math_or_padding_is_not_a_win(self):
        self.assertFalse(prefer(record({'exp': 1024}), record({}, 1025), (8,), (8,)))
        self.assertFalse(prefer(record({'exp': 1024}), record({}, matrices=8193), (8,), (8,)))

    def test_unpriced_tradeoffs_and_missing_evidence_keep_original(self):
        self.assertFalse(prefer(record({'exp': 1024}), record({'tanh': 1}), (8,), (8,)))
        self.assertFalse(prefer(record({'exp': 1024}), None, (8,), (8,)))
        self.assertFalse(prefer(None, record({}), (8,), (8,)))

    def test_repeated_work_tracks_retention(self):
        p = input_tensor('x', (32, 256)).exp()
        outputs = (p.sum(0), p.sum(1))
        graph = Kernel('reuse', outputs)
        groups = tuple((node,) for node in outputs)
        raw = expression_cost(graph.nodes, groups, (), {})
        retained = expression_cost(graph.nodes, groups, (p,), {})
        self.assertEqual(dict(raw[0]), {'exp': 8192})
        self.assertEqual(dict(raw[1]), {'exp': 8192})
        self.assertEqual(raw[0], retained[0])
        self.assertEqual(dict(retained[1]), {'exp': 0})

    def test_materialized_values_do_not_repeat_producers(self):
        p = input_tensor('x', (8, 32)).exp()
        outputs = (p.sum(0), p.sum(1))
        graph = Kernel('materialized', outputs)
        self.assertIsNone(expression_cost(graph.nodes, tuple((n,) for n in outputs), (), {p: 'ready'}))

    def test_single_consumer_has_no_repeated_work(self):
        p = input_tensor('x', (8, 32)).tanh()
        graph = Kernel('single', p.sum(1))
        cost = expression_cost(graph.nodes, ((graph.outputs[0],),), (), {})
        self.assertEqual(dict(cost[1]), {'tanh': 0})

    def test_cost_metadata_survives_clone_and_replace(self):
        x = input_tensor('x', (32, 64), 'bf16')
        w = input_tensor('w', (64, 256), 'bf16')
        graph = Kernel('product', x @ w)
        costs = (((('exp', 8192),), (('exp', 8192),)),)
        program = LoopProgram(graph, Schedule(), [], 0, expression_costs=costs)
        expected = dict(intrinsic={'exp': 8192}, repeated={'exp': 8192}, matrices={'bf16': 524288})
        for item in (program, clone_program(program), replace(program, workspace_bytes=64)):
            self.assertEqual(item.expression_costs, costs)
            self.assertEqual(summarize(item, graph), expected)


if __name__ == '__main__':
    unittest.main()
