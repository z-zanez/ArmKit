"""Private indexed reads are stable leaves, not full-source demand proofs."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, arange, for_loop, gather, input_tensor, scatter
from aks.region_reuse import ordered_snapshots, shared_expressions


def graph(dtype='bf16', m=17, k=33, masked=False):
    size = m * k
    x = input_tensor('x', (4, k, m))
    w = input_tensor('w', (k, k), dtype)
    count = input_tensor('count', (), 'i32')
    offset = input_tensor('offset', (), 'i32')

    def body(i, state, weight, start):
        indices = arange(size) + start + i
        read = gather(state.reshape(4 * size), indices,
                      mask=(arange(size) % 7).ne(0) if masked else True, other=.125).reshape(k, m)
        value = (read * .01).exp()
        total = value.sum(0, keepdims=True, order='ordered')
        product = (value.cast(dtype).T @ weight).T
        update = product * .125 + total * .001
        saved = scatter(state.reshape(4 * size), arange(size), update.reshape(size)).reshape(4, k, m)
        return saved + state * .125

    return Kernel('private_read_reuse', for_loop(count, x, body, captures=(w, offset)))


class PrivateReadReuseTests(unittest.TestCase):
    def test_private_snapshot_is_stable_without_claiming_whole_source_demand(self):
        from aks.region_reuse import full_demand
        x = input_tensor('x', (4, 17, 19))
        offset = input_tensor('offset', (), 'i32')
        read = gather(x.reshape(1292), arange(323) + offset,
                      mask=(arange(323) % 5).ne(0), other=.25)
        value = (read.reshape(17, 19) * .01).exp()
        kernel = Kernel('private', (value.sum(0), value.sum(1)))
        self.assertEqual(shared_expressions(kernel.nodes, {x: (0, 'f32')}), {value})
        self.assertFalse(shared_expressions(kernel.nodes, {}))
        stable = ordered_snapshots(kernel.nodes, {x: (0, 'f32')})
        demanded = full_demand((value,), (), stable)
        self.assertIn(value, demanded)
        self.assertNotIn(read, demanded)
        self.assertNotIn(x, demanded)
        partial = value.reshape(323)
        partial = gather(partial, arange(3))
        self.assertFalse(shared_expressions(Kernel('partial', (partial.sum(0), partial.max(0))).nodes,
                                           {x: (0, 'f32')}))

    def test_pending_index_effect_stops_reuse(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        x = input_tensor('x', (1292,))
        token = assertion(as_tensor(0, 'i32'), as_tensor(True, 'bool'), 'index', 'private')
        read = gather(x, after(token, arange(323))).reshape(17, 19)
        value = read.exp()
        kernel = Kernel('ordered', (value.sum(0), value.sum(1)))
        absent = tuple(n for n in kernel.nodes if n is not token)
        self.assertFalse(shared_expressions(absent, {x: (0, 'f32')}))
        self.assertEqual(shared_expressions(absent, {x: (0, 'f32')}, evaluated=(token,)), {value})

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_native_indexed_state_reuse(self):
        import numpy as np
        from aks import bfloat16_dtype, region_reuse
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'private-read-cache')
        rng = np.random.default_rng(110101)
        for backend in ('c', 'llvm'):
            for dtype in ('f32', 'bf16'):
                for masked in (False, True):
                    m, k = 17, 33
                    kernel = graph(dtype, m, k, masked)
                    schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                        bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                    with patch.object(region_reuse, 'shared_expressions', return_value=frozenset()):
                        before = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                    chosen, original = [], region_reuse.shared_expressions

                    def track(*args, **kwargs):
                        result = original(*args, **kwargs)
                        chosen.extend(result)
                        return result

                    with patch.object(region_reuse, 'shared_expressions', track):
                        after = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                    self.assertTrue(chosen)
                    data = guarded_copy(rng.normal(0, .1, (4, k, m)).astype('f4'))
                    weight = guarded_copy(rng.normal(0, .01, (k, k)).astype(
                        bfloat16_dtype() if dtype == 'bf16' else 'f4'))
                    count = guarded_copy(np.array(0, 'i4'))
                    offset = guarded_copy(np.array(0, 'i4'))
                    outputs = [guarded_empty(data.array.shape, 'f4') for _ in range(2)]
                    scratch = [guarded_empty(e.workspace_bytes, 'u1') for e in (before, after)]
                    calls = [e.prepare(x=data.array, w=weight.array, count=count.array, offset=offset.array,
                                       outputs=(out.array,), workspace=ws.array)
                             for e, out, ws in zip((before, after), outputs, scratch)]
                    for first, trips in ((0, 0), (0, 1), (7, 3), (-8, 2), (4*k*m-7, 1),
                                         (-2147483648, 1), (2147483640, 2)):
                        offset.array[...], count.array[...] = first, trips
                        data.array[...] = rng.normal(0, .1, data.array.shape)
                        for ws in scratch:
                            ws.array.fill(173)
                        for call in calls:
                            call()
                        np.testing.assert_array_equal(outputs[0].array.view('u4'), outputs[1].array.view('u4'))
                        expected = kernel.interpret(x=data.array, w=weight.array,
                                                    count=count.array, offset=offset.array)[0]
                        np.testing.assert_allclose(outputs[1].array, expected, rtol=.005, atol=3e-6)
                        for guard in (data, weight, count, offset, *outputs, *scratch):
                            guard.check()


if __name__ == '__main__':
    unittest.main()
