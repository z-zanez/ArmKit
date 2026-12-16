import unittest
import numpy as np
from aks import Kernel, arange, for_loop, input_tensor, select
from aks.assertions import after, assertion
from aks.control_flow import loop_key, loop_region
from aks.ir import as_tensor
from aks.loop_peeling import peel


def recurrence(checked=False):
    state = input_tensor('state', (64, 129))
    x, w = input_tensor('x', (64, 3)), input_tensor('w', (3, 129))
    def outer(i, carry, x, w):
        mask = i * 128 + arange(129) < 1153
        def inner(j, value, x, w, mask):
            value = select(mask, value * .5 + x @ w, -.125)
            if checked:
                value = after(assertion(as_tensor(0, 'i32'), j < 2, 'step', 'nested'), value)
            return value
        return for_loop(2, carry, inner, captures=(x, w, mask))
    return Kernel('nested_projection', for_loop(10, state, outer, captures=(x,w)))


class NestedTailTests(unittest.TestCase):
    def test_outer_split_preserves_state_and_final_mask(self):
        graph = recurrence()
        result = peel(graph)
        loops = {loop_key(n):loop_region(n) for n in result.nodes if n.op == 'loop_result'}
        self.assertEqual(len(loops), 2)
        rng = np.random.default_rng(45)
        inputs = {n.attr('name'): rng.normal(size=n.shape).astype('f4') for n in graph.inputs}
        np.testing.assert_array_equal(graph.interpret(**inputs)[0], result.interpret(**inputs)[0])
        self.assertEqual(result.to_json(), peel(result).to_json())

    def test_nested_assertion_is_preserved(self):
        graph = recurrence(checked=True)
        self.assertIs(peel(graph),graph)
