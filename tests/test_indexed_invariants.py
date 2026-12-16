"""Cache private indexed broadcasts within a reduction, never across updates."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, arange, for_loop, gather, input_tensor, select
from aks import consumer_reduction
from test_consumer_invariants import driver


def graph(dtype='bf16', m=17, k=33, masked=False):
    x = input_tensor('x', (k, m))
    w = input_tensor('w', (k, k), dtype)
    count = input_tensor('count', (), 'i32')
    offset = input_tensor('offset', (), 'i32')

    def body(i, state, weight, start):
        index = arange(m) + start + i
        shift = gather(state.reshape(k*m), index,
                       mask=(arange(m) % 7).ne(0) if masked else True, other=.125).reshape(1, m)
        shift = select(shift > 0, shift, shift*.5)
        p = (state*.01-shift).exp()
        return weight @ p.cast(dtype)*.1 + p.sum(0, keepdims=True, order='ordered')*.001

    return Kernel('indexed_invariant', for_loop(count, x, body, captures=(w, offset)))


class IndexedInvariants(unittest.TestCase):
    def test_private_reads_and_index_dependencies(self):
        x = input_tensor('x', (33, 17))
        start = input_tensor('start', (), 'i32')
        read = gather(x.reshape(561), arange(17)+start,
                      mask=(arange(17) % 7).ne(0), other=.125).reshape(1, 17)
        shift = select(read > 0, read, read*.5)
        producer = (x-shift).exp()
        d = driver(x)
        self.assertFalse(consumer_reduction._invariant_nodes(d, producer))
        d.region_values[start] = 'iteration_index'
        self.assertEqual(consumer_reduction._invariant_nodes(d, producer), (shift,))
        d.filling_materialized.add(x)
        self.assertFalse(consumer_reduction._invariant_nodes(d, producer))
        d = driver()
        d.region_values[start] = 'iteration_index'
        self.assertFalse(consumer_reduction._invariant_nodes(d, producer))

    def test_unfinished_effect_is_not_hoisted(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        x = input_tensor('x', (33, 17))
        token = assertion(as_tensor(0, 'i32'), as_tensor(True, 'bool'), 'index', 'private')
        read = gather(x.reshape(561), after(token, arange(17))).reshape(1, 17)
        d = driver(x)
        self.assertFalse(consumer_reduction._invariant_nodes(d, (x-read).exp()))
        d.completed_capture_effect = lambda node: node is token
        self.assertEqual(consumer_reduction._invariant_nodes(d, (x-read).exp()), (read,))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_native_changing_private_state(self):
        import numpy as np
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'indexed-invariant-cache')
        rng = np.random.default_rng(110103)
        for backend in ('c', 'llvm'):
            for dtype in ('f32', 'bf16'):
                for masked in (False, True):
                    with self.subTest(backend=backend, dtype=dtype, masked=masked):
                        kernel = graph(dtype, masked=masked)
                        schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                            bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                        with patch.object(consumer_reduction, '_invariant_cache', return_value={}):
                            before = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                        original, choices = consumer_reduction._invariant_nodes, []
                        def traced(*args):
                            selected = original(*args)
                            choices.extend(selected)
                            return selected
                        with patch.object(consumer_reduction, '_invariant_nodes', traced):
                            after = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                        self.assertTrue(choices)
                        data = guarded_copy(rng.normal(0, .1, (33, 17)).astype('f4'))
                        weight = guarded_copy(rng.normal(0, .01, (33, 33)).astype(
                            bfloat16_dtype() if dtype == 'bf16' else 'f4'))
                        count, offset = guarded_copy(np.array(0, 'i4')), guarded_copy(np.array(0, 'i4'))
                        outputs = [guarded_empty(data.array.shape, 'f4') for _ in range(2)]
                        scratch = [guarded_empty(e.workspace_bytes, 'u1') for e in (before, after)]
                        calls = [e.prepare(x=data.array, w=weight.array, count=count.array, offset=offset.array,
                                           outputs=(out.array,), workspace=ws.array)
                                 for e, out, ws in zip((before, after), outputs, scratch)]
                        for first, trips in ((0, -1), (0, 0), (0, 1), (7, 3), (-8, 2), (554, 1),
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
