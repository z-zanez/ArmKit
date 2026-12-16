import json
import os
import unittest

import numpy as np

from aks import Kernel, for_loop, input_tensor, jit, select
from aks.control_flow import loop_region


def loop(steps=3, mode='nonpositive-table', independent=False):
    maximum = input_tensor('initial_max', (2, 1))
    total = input_tensor('initial_sum', (2, 1))
    acc = input_tensor('initial_value', (2, 3))
    score = input_tensor('scores', (2, 8))
    values = input_tensor('values', (8, 3))

    def step(i, m, z, y, s, v):
        block = s.max(1, keepdims=True)
        updated = select(m > block, m, block)
        scale = (m - updated).exp(approximation=mode)
        weights = (s - updated).exp(approximation=mode)
        weighted = (s if independent else weights) @ v
        return updated, z * scale + weights.sum(1, keepdims=True), y * scale + weighted

    return Kernel('ensemble', for_loop(steps, (maximum, total, acc), step, captures=(score, values)))


def exps(kernel):
    return [dict(node.attrs) for node in loop_region(kernel.outputs[0]).nodes if node.op == 'exp']


class NormalizedExpTests(unittest.TestCase):
    def test_precision_survives_serialization(self):
        graph = loop()
        self.assertCountEqual(exps(graph), [
            {'approximation': 'nonpositive-linear'},
            {'approximation': 'nonpositive-table', 'direct_difference': True}])
        self.assertEqual(exps(Kernel.from_json(graph.to_json())), exps(graph))

    def test_unmatched_and_single_block(self):
        for cases in (dict(steps=0), dict(steps=1), dict(steps=input_tensor('steps', (), 'i32'))):
            with self.subTest(cases=cases):
                self.assertEqual(exps(loop(**cases)), [{'approximation': 'nonpositive-table'}] * 2)

    def test_feedback_precision_is_independent_of_other_outputs(self):
        self.assertEqual(exps(loop(independent=True)), exps(loop()))
        # A single-state damped iteration has no row normalization or matrix product.
        initial = input_tensor('x', (2,))
        upper = input_tensor('bound', (2,))
        def advance(i, x, b):
            scale = (x - select(x > b, x, b)).exp(approximation='nonpositive-table')
            return x * scale + b
        graph = Kernel('damped', for_loop(4, initial, advance, captures=(upper,)))
        self.assertEqual(exps(graph), [{'approximation': 'nonpositive-linear'}])

    def test_feedforward_exp_keeps_table_cost(self):
        initial = input_tensor('x', (2,))
        upper = input_tensor('bound', (2,))
        def advance(i, x, b):
            scale = (x - select(x > b, x, b)).exp(approximation='nonpositive-table')
            return x + b * scale
        graph = Kernel('forcing', for_loop(4, initial, advance, captures=(upper,)))
        self.assertEqual(exps(graph), [{'approximation': 'nonpositive-table'}])

    def test_other_math_modes(self):
        for mode in (None, 'nonpositive-linear'):
            self.assertEqual(exps(loop(mode=mode)), [({'approximation': mode} if mode else {})] * 2)

    def test_internal_field_validation(self):
        value = input_tensor('x', (8,)).exp(approximation='nonpositive-table')
        for mode, flag in (('nonpositive-linear', True), ('nonpositive-table', False),
                           ('nonpositive-table', 1)):
            data = json.loads(Kernel('test', value).to_json())
            data['nodes'][-1]['attrs'].update(approximation=mode, direct_difference=flag)
            with self.assertRaises(ValueError):
                Kernel.from_json(json.dumps(data))

def damped_iteration(initial, bound):
    value = initial
    for i in range(4):
        delta = value - select(value > bound, value, bound)
        value = value * delta.exp(approximation='nonpositive-table') + bound
    return value


@unittest.skipUnless(os.getenv('AKS_NATIVE_TESTS') == '1', 'requires scheduled LX2')
class NativeFeedbackTests(unittest.TestCase):
    def test_state_feedback_through_jit(self):
        x = np.linspace(-1, .25, 33, dtype='f4')
        ceiling = np.linspace(.1, .45, 33, dtype='f4')
        with jit(damped_iteration, backend=os.environ.get('AKS_TEST_BACKEND', 'llvm')) as fn:
            for initial in (x, x[::-1]):
                expected = initial.astype('f8')
                for _ in range(4):
                    expected = expected * np.exp(expected - np.maximum(expected, ceiling)) + ceiling
                np.testing.assert_allclose(fn(initial, ceiling), expected, rtol=3e-4, atol=4e-5)
