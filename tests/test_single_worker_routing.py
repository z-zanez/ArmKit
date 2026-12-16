import ctypes
import os
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from aks import arange, jit
from aks.pool import NativePool, PoolError
from aks.runtime import PreparedCall


def sort_and_count(keys, bins):
    values, indices = keys.sort()
    counts = keys.reshape(-1, 1).eq(arange(bins)).cast('i32').sum(0)
    return values, indices, counts


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires native workers')
class RoutingTests(unittest.TestCase):
    def test_domain_hint_and_stable_fallback_on_replay(self):
        keys = np.zeros(19, dtype='i4')
        for backend in ('c', 'llvm'):
            with jit(sort_and_count, backend=backend) as fn:
                for bins in (1, 3, 8):
                    with fn.prepare(keys, bins) as call:
                        valid = (np.arange(keys.size) * 5) % bins
                        outside = valid.copy()
                        outside[::4] = np.iinfo('i4').min
                        outside[1::6] = np.iinfo('i4').max
                        for inputs in (valid, outside, valid[::-1], np.zeros_like(valid)):
                            keys[:] = inputs
                            values, order, counts = call()
                            expected = np.argsort(keys, kind='stable')
                            np.testing.assert_array_equal(values, keys[expected])
                            np.testing.assert_array_equal(order, expected)
                            np.testing.assert_array_equal(counts, (keys[:, None] == np.arange(bins)).sum(0))

    def test_thread_affinity_failure_and_replay(self):
        affinity = os.sched_getaffinity(0)
        cpus = sorted(affinity)
        if len(cpus) < 2:
            self.skipTest('needs two eligible CPUs')
        seen = []
        fail = [False]
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)

        def record(index):
            seen.append((index, threading.get_native_id()))
            return 9 if fail[0] and index == 1 else 0

        callbacks = [prototype(lambda *_, i=i: record(i)) for i in range(3)]
        calls = [PreparedCall(SimpleNamespace(_call=callback, _check_target=lambda *_: None),
                              (), (), np.empty(0, 'u1')) for callback in callbacks]
        with NativePool(1, cpus=[cpus[0]]) as pool:
            plan = pool.prepare_graph(calls, dependencies=((0, 2),))
            try:
                for cpu in cpus[:2]:
                    os.sched_setaffinity(0, {cpu})
                    seen.clear()
                    plan()
                    self.assertEqual(sorted(i for i, _ in seen), [0, 1, 2])
                    expected = threading.get_native_id() if cpu == cpus[0] else pool.workers[0]['tid']
                    self.assertEqual({tid for _, tid in seen}, {expected})
                    self.assertEqual(os.sched_getaffinity(0), {cpu})
                    fail[0] = True
                    with self.assertRaises(PoolError) as failed:
                        plan()
                    self.assertEqual(failed.exception.task_status, 9)
                    fail[0] = False
                    plan()
            finally:
                os.sched_setaffinity(0, affinity)
