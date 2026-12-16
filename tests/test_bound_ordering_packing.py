"""Bound region tokens preserve ordering without forcing repeated data packing."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, for_loop, input_tensor
from aks import region_operands
from aks.assertions import after
from aks.control_flow import loop_region
from aks.loop_state import state_plan
from aks.packed_reads import _eager_token


def fixture():
    a = input_tensor('a', (17, 33), 'bf16')
    b = input_tensor('b', (33, 19), 'bf16')
    x = input_tensor('x', (17, 19))
    token = input_tensor('token', (), 'i32')
    count = input_tensor('count', (), 'i32')
    result = for_loop(count, (x, token), lambda i, s, t, left, right:
        (s * .5 + after(t, left) @ right, t + 1), captures=(a, b))
    return Kernel('bound_ordering_packing', result)


class BoundOrderingPackingTests(unittest.TestCase):
    def test_requires_initialized_scalar_token_and_invariant_data(self):
        node = fixture().outputs[0]
        region = loop_region(node)
        leaders, moving = state_plan(region, node.args[1:3])
        token = next(n for n in region.inputs if n.attr('name') == 'state_1')
        old = region_operands.invariant_snapshot_views(region.nodes, leaders, moving, {})
        new = region_operands.invariant_snapshot_views(
            region.nodes, leaders, moving, {token: (0, 'i32')})
        self.assertEqual(len(new - old), 1)
        self.assertEqual(next(iter(new - old)).shape, (17, 33))
        self.assertFalse(_eager_token(token))
        for shape, dtype in (((1,), 'i32'), ((), 'f32')):
            other = input_tensor('other', shape, dtype)
            self.assertFalse(region_operands._bound_ordering_token(other, {other: (0, dtype)}))
        a = input_tensor('a', (17, 33), 'bf16')
        b = input_tensor('b', (33, 19), 'bf16')
        x = input_tensor('x', (17, 19))
        t = input_tensor('token', (), 'i32')
        count = input_tensor('count', (), 'i32')
        changing = for_loop(count, (a, t, x), lambda i, left, order, out, right:
            ((left.cast('f32') * .5).cast('bf16'), order + 1,
             out + after(order, left) @ right), captures=(b,))[0]
        region = loop_region(changing)
        leaders, moving = state_plan(region, changing.args[1:4])
        token = next(n for n in region.inputs if n.attr('name') == 'state_1')
        old = region_operands.invariant_snapshot_views(region.nodes, leaders, moving, {})
        new = region_operands.invariant_snapshot_views(
            region.nodes, leaders, moving, {token: (0, 'i32')})
        self.assertEqual(new, old)

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'native worker')
    def test_zero_trips_replay_and_input_preservation(self):
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty

        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'bound-ordering-cache')
        graph = fixture()
        rng = np.random.default_rng(110209)
        schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard',
                            workspace_reuse=True, state_rotation=True)
        for backend in ('c', 'llvm'):
            with patch.object(region_operands, '_bound_ordering_token',
                              lambda token, materialized: _eager_token(token)):
                before = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
            optimized = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
            inputs = {name: guarded_copy(rng.normal(0, .2, shape).astype(dtype))
                for name, shape, dtype in (
                    ('a', (17, 33), bfloat16_dtype()),
                    ('b', (33, 19), bfloat16_dtype()), ('x', (17, 19), 'f4'))}
            inputs.update(token=guarded_copy(np.array(7, 'i4')),
                          count=guarded_copy(np.array(0, 'i4')))
            outputs = [(guarded_empty((17, 19), 'f4'), guarded_empty((), 'i4')) for _ in range(2)]
            scratch = [guarded_empty(exe.workspace_bytes, 'u1') for exe in (before, optimized)]
            calls = [exe.prepare(**{key: value.array for key, value in inputs.items()},
                                 outputs=tuple(value.array for value in out), workspace=ws.array)
                     for exe, out, ws in zip((before, optimized), outputs, scratch)]
            for steps in (-1, 0, 1, 3, 7):
                inputs['count'].array[...] = steps
                inputs['x'].array[...] = rng.normal(0, .2, (17, 19))
                originals = {key: value.array.copy().view('u1')
                             for key, value in inputs.items() if value.array.ndim}
                for ws in scratch:
                    ws.array.fill(173)
                for call in calls:
                    call()
                for old, new in zip(*outputs):
                    np.testing.assert_array_equal(old.array, new.array)
                for key, values in originals.items():
                    np.testing.assert_array_equal(inputs[key].array.view('u1'), values)
                for guard in (*inputs.values(), *scratch, *outputs[0], *outputs[1]):
                    guard.check()


if __name__ == '__main__':
    unittest.main()
