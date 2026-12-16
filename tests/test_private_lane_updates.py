import unittest
from unittest.mock import patch

from aks import Schedule, input_tensor, jit
from aks.codegen import CEmitter, LLVMEmitter
from aks.control_flow import loop_region
from aks.lowering import lower
from aks.seed_window import seed_prefix
from aks import lane_updates


def prefix(x, denominator):
    state = x / denominator
    for row in range(1, x.shape[0]):
        state = state.updated(row, state[row - 1] + x[row])
    return state


def partial(x, denominator):
    state = x / denominator
    for row in range(1, x.shape[0] - 1):
        state = state.updated(row, state[row - 1] + x[row])
    return state


def ahead(x, denominator):
    state = x / denominator
    for row in range(1, x.shape[0] - 1):
        state = state.updated(row, state[row + 1] + x[row])
    return state


class PrivateLaneUpdates(unittest.TestCase):
    def trace(self, fn, shape, dtype):
        with jit(fn) as entry:
            graph, _ = entry.definition.trace_result(
                *(input_tensor(name, shape, dtype) for name in entry.definition.signature.parameters))
        return graph

    def test_overwrite_and_lane_lowering(self):
        for dtype in ("f32", "f64"):
            for shape in ((7, 19), (11, 33)):
                with self.subTest(dtype=dtype,shape=shape):
                    graph = self.trace(prefix, shape, dtype)
                    loop = next(n for n in graph.nodes if n.op == "loop_result")
                    self.assertEqual(seed_prefix(loop_region(loop), 0, shape[0]-1), shape[1])
                    with patch.object(lane_updates,"lower",return_value=None):
                        original = lower(graph,Schedule())
                    candidate = lower(graph,Schedule())
                    for emitter in (CEmitter, LLVMEmitter):
                        self.assertNotEqual(emitter().emit(original),emitter().emit(candidate))
                    self.assertLessEqual(candidate.workspace_bytes,original.workspace_bytes)

    def test_seed_window_preserves_unwritten_tail_and_future_reads(self):
        for fn in (partial, ahead):
            graph = self.trace(fn, (11, 33), "f64")
            loop = next(n for n in graph.nodes if n.op == "loop_result")
            self.assertIsNone(seed_prefix(loop_region(loop), 0, loop.args[0].attr("value")))
