"""Large closed streams need packed storage, not a full retained FP32 tensor."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, constant_table, for_loop, input_tensor
from aks import consumer_reduction as cr
from test_consumer_reduction import driver_for


class UncachedConsumerTests(unittest.TestCase):
    def fixture(self, rows=257, width=65, extra=False):
        p = input_tensor('x', (rows, width)).exp()
        total = p.sum(0, keepdims=True, order='ordered')
        product = p.cast('bf16').T @ input_tensor('w', (rows, 19), 'bf16')
        graph = Kernel('large_stream', (total, product, p) if extra else (total, product))
        driver = driver_for(graph)
        driver.region_vectorize, driver.materialized = True, {}
        return driver, p, total

    def test_large_closed_stream_bypasses_only_cache_size_limit(self):
        driver, p, total = self.fixture()
        self.assertIsNone(cr.packed_consumers(driver, (total,), p))
        self.assertIsNotNone(cr.packed_consumers(driver, (total,), p, element_limit=None))
        sentinel = object()
        with patch.object(cr, '_lower', return_value=sentinel) as lower:
            self.assertIs(cr.lower_uncached_stream(driver, (total,), ()), sentinel)
            self.assertIs(lower.call_args.args[2], p)

    def test_escaping_cached_once_and_small_producers_keep_existing_paths(self):
        with patch.object(cr, '_lower', side_effect=AssertionError('unexpected selection')):
            driver, p, total = self.fixture(extra=True)
            self.assertIsNone(cr.lower_uncached_stream(driver, (total,), ()))
            driver, p, total = self.fixture()
            self.assertIsNone(cr.lower_uncached_stream(driver, (total,), (p,)))
            self.assertIsNone(cr.lower_uncached_stream(driver, (total,), (), once=(total,)))
            self.assertIsNone(cr.lower_uncached_stream(driver, (total,), (), once=(p,)))
            driver.materialized[p] = (0, 'f32')
            self.assertIsNone(cr.lower_uncached_stream(driver, (total,), ()))
            driver, p, total = self.fixture(33, 17)
            self.assertIsNone(cr.lower_uncached_stream(driver, (total,), ()))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeUncachedConsumerTests(unittest.TestCase):
    def test_large_tails_fresh_inputs_and_special_values(self):
        import numpy as np
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'uncached-consumer-cache')
        rng = np.random.default_rng(211025)
        for backend in ('c', 'llvm'):
            for dtype, rows, width in (('bf16', 257, 65), ('f16', 17, 1025)):
                with self.subTest(backend=backend, dtype=dtype):
                    x = input_tensor('x', (rows, width))
                    w = input_tensor('w', (rows, rows), dtype)
                    trips = input_tensor('trips', (), 'i32')
                    initial = constant_table((0.0,)).broadcast_to((1, width))
                    def body(i, total, state, weight):
                        probability = (state*.01).exp()
                        total = probability.sum(0, keepdims=True, order='ordered')
                        return total, (weight @ probability.cast(dtype))*.01
                    graph = Kernel('large_closed_recurrence', for_loop(trips, (initial, x), body, captures=(w,)))
                    schedule = Schedule(matrix_engine='sme', tile=(16, 64, 32), workspace_reuse=True,
                                        state_rotation=True, bf16_mode='sme-standard' if dtype=='bf16' else 'strict')
                    with patch.object(cr, 'lower_uncached_stream', return_value=None):
                        baseline = compiler.build(graph, schedule=schedule, backend=backend)
                    with patch.object(cr, 'lower_uncached_stream', wraps=cr.lower_uncached_stream) as selected:
                        candidate = compiler.build(graph, schedule=schedule, backend=backend)
                    self.assertTrue(selected.called)
                    # The packed destination is marked by the generated lowering.
                    from aks.arm_pipeline import planned_arm_program
                    from aks.target import Target
                    from aks.vector_phases import walk
                    program = planned_arm_program(graph, backend, schedule, Target.host())
                    self.assertTrue(any(i.attrs.get('consumer_packed_reduction') for i in walk(program.body)))
                    data = dict(x=guarded_copy(np.zeros(x.shape, 'f4')),
                                w=guarded_copy(np.zeros(w.shape, w.dtype.numpy_name)),
                                trips=guarded_copy(np.array(1, 'i4')))
                    pair = (baseline, candidate)
                    outputs = [[guarded_empty(n.shape, 'f4') for n in graph.outputs] for _ in pair]
                    scratch = [guarded_empty((e.workspace_bytes,), 'u1') for e in pair]
                    calls = [e.prepare(**{k:v.array for k,v in data.items()},
                                       outputs=tuple(o.array for o in out), workspace=ws.array)
                             for e,out,ws in zip(pair, outputs, scratch)]
                    for count, special in ((0, False), (1, False), (2, False), (1, True)):
                        data['trips'].array[...] = count
                        data['x'].array[...] = rng.normal(0, .3, x.shape)
                        data['w'].array[...] = rng.normal(0, .01, w.shape)
                        if special:
                            data['x'].array.flat[:6] = [np.nan, np.inf, -np.inf, 0, -0., 1e-38]
                        for call in calls:
                            call()
                        for old, new in zip(*outputs):
                            np.testing.assert_array_equal(np.isnan(old.array), np.isnan(new.array))
                            finite = ~np.isnan(old.array)
                            np.testing.assert_array_equal(old.array.view('u4')[finite], new.array.view('u4')[finite])
                        for allocation in (*data.values(), *scratch, *outputs[0], *outputs[1]):
                            allocation.check()
                    print('UNCACHED_CONSUMER_PASS', backend, dtype, rows, width, flush=True)


if __name__ == '__main__':
    unittest.main()
