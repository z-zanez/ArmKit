from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from aks import Kernel, Loop, LoopCall, input_tensor, jit, program_id
from aks.pool import NativePool, PoolError
from aks.pool_trace import PoolTrace, _Summary, _format
from aks.runtime import Compiler, PreparedCall


def grid_value(x):
    return x + program_id(0).cast('f32')


class PoolTraceContractTests(unittest.TestCase):
    def test_exact_time_status_and_truncation(self):
        rows = [dict(submission=1, task=2, started_ns=1100, finished_ns=1600, tid=9, cpu=2, status=7)]
        summary = dict(started_ns=1000, finished_ns=2000, count=1, dropped=3, submissions=1)
        result = _format(rows, summary, [dict(tid=9)], 123)
        self.assertEqual(result['traceEvents'][0]['ts'], .1)
        self.assertEqual(result['traceEvents'][0]['dur'], .5)
        self.assertEqual(result['traceEvents'][0]['args']['status'], 7)
        self.assertTrue(result['otherData']['truncated'])
        self.assertEqual(json.loads(json.dumps(result)), result)
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            _format(rows + rows, summary, [], 123)
        with self.assertRaisesRegex(ValueError, 'clock'):
            _format([], dict(summary, started_ns=0), [], 123)

    def pool(self):
        pool = NativePool.__new__(NativePool)
        pool._pid, pool._pointer = os.getpid(), ctypes.c_void_p(1)
        pool._condition, pool._borrowed, pool._closing = threading.Condition(), 0, False
        def end(pointer, records, capacity, output):
            summary = ctypes.cast(output, ctypes.POINTER(_Summary)).contents
            summary.started_ns, summary.finished_ns = 100, 200
            return 0
        pool._handle = SimpleNamespace(aks_pool_trace_begin=Mock(return_value=0),
                                      aks_pool_trace_end=Mock(side_effect=end), aks_pool_destroy=Mock(return_value=0))
        self.addCleanup(pool.close)
        return pool

    def test_lifetime_nested_close_failure_and_one_shot(self):
        pool = self.pool()
        with patch.object(NativePool, 'workers', property(lambda _: ())):
            capture = pool.trace()
            with self.assertRaisesRegex(ValueError, 'task failed'):
                with capture:
                    with self.assertRaisesRegex(RuntimeError, 'finish'): pool.close()
                    with self.assertRaisesRegex(RuntimeError, 'active trace'):
                        with pool.trace(): pass
                    raise ValueError('task failed')
            self.assertEqual(capture.report['otherData']['summary']['count'], 0)
            self.assertIsNone(pool._trace_capture)
            self.assertEqual(pool._borrowed, 0)
            with self.assertRaisesRegex(RuntimeError, 'one-shot'):
                with capture: pass
            with pool.trace(): pass

    def test_rejected_capacity_old_library_and_closing_race(self):
        pool = self.pool()
        for capacity in (0, True, 1000001, 1.5):
            with self.assertRaises(ValueError): pool.trace(capacity=capacity)
        with self.assertRaises(TypeError): PoolTrace(object())
        def workers(_):
            pool._closing = True
            return ()
        with patch.object(NativePool, 'workers', property(workers)):
            with self.assertRaisesRegex(RuntimeError, 'closing'):
                with pool.trace(): pass
        pool._closing = False
        self.assertIsNone(getattr(pool, '_trace_capture', None))
        del pool._handle.aks_pool_trace_begin
        with self.assertRaises(NotImplementedError):
            with pool.trace(): pass


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native pool execution')
class NativePoolTraceTests(unittest.TestCase):
    def setUp(self):
        self.compiler = Compiler()
        self.pool = NativePool(2, compiler=self.compiler)
        self.addCleanup(self.pool.close)
        self.prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                                         ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)

    def callback(self, action):
        function = self.prototype(lambda *_: action())
        return PreparedCall(SimpleNamespace(_call=function, _check_target=lambda *_: None), (), (), np.empty(0, 'u1'))

    def save(self, label, capture):
        if os.environ.get('AKS_POOL_TRACE_OUTPUT'):
            root = Path(os.environ['AKS_POOL_TRACE_OUTPUT'])
            root.mkdir(parents=True, exist_ok=True)
            with (root / (label + '.json')).open('x') as stream:
                json.dump(capture.report, stream, indent=2)

    def test_compiled_backends_policies_stages_and_loops(self):
        pool = self.pool
        for backend in ('llvm', 'c'):
            x = input_tensor('x', (17,))
            executable = self.compiler.build(Kernel('traced_pointwise', x * 2 + 1), backend=backend)
            source = np.arange(17, dtype='f4')
            calls = [executable.prepare(x=source) for _ in range(5)]
            with pool.trace() as capture:
                for policy in ('static', 'dynamic', 'caller'):
                    pool.prepare(calls)(policy=policy)
                pool.prepare_stages((calls[:2], calls[2:3], calls[3:]),
                                    policies=('static', 'caller', 'dynamic'))()
                pool.prepare_loop((Loop(0, 3, (LoopCall(calls[0]),)),))()
            self.assertEqual(capture.summary['count'], 23)
            self.assertEqual(capture.summary['submissions'], 5)
            for index in range(1, 5):
                self.assertEqual(sorted(r['task'] for r in capture.records if r['submission'] == index), list(range(5)))
            self.assertEqual([r['task'] for r in capture.records if r['submission'] == 5], [0, 1, 2])
            worker_tids = {r['tid'] for r in pool.workers}
            self.assertTrue(all(r['tid'] in worker_tids for r in capture.records if r['submission'] in (1, 2)))
            self.assertTrue(all(r['tid'] == threading.get_native_id() for r in capture.records if r['submission'] == 3))
            for call in calls: np.testing.assert_array_equal(call.outputs[0], source * 2 + 1)
            self.save(backend + '-policies', capture)

    def test_ready_dependencies_overlap_and_cancelled_tail(self):
        pool = self.pool
        entered, child_done = threading.Event(), threading.Event()
        def slow():
            entered.set()
            return 0 if child_done.wait(5) else 91
        def child():
            if not entered.wait(5): return 92
            child_done.set()
            return 0
        graph = pool.prepare_graph([self.callback(lambda: 0), self.callback(slow), self.callback(child)],
                                   dependencies=((0, 2),), policy='ready')
        with pool.trace() as capture: graph()
        rows = {r['task']: r for r in capture.records}
        self.assertLessEqual(rows[0]['finished_ns'], rows[2]['started_ns'])
        self.assertLess(rows[1]['started_ns'], rows[2]['finished_ns'])
        self.assertLess(rows[2]['started_ns'], rows[1]['finished_ns'])
        self.save('ready', capture)
        entered.clear()
        release = threading.Event()
        def waiting():
            entered.set()
            return 0 if release.wait(5) else 93
        plan = pool.prepare_graph([self.callback(waiting), self.callback(lambda: 0)],
                                  dependencies=((0, 1),), policy='ready')
        with pool.trace() as cancelled, ThreadPoolExecutor(1) as executor:
            future = executor.submit(plan)
            try:
                self.assertTrue(entered.wait(3))
                self.assertTrue(pool.cancel())
            finally: release.set()
            with self.assertRaises(PoolError) as error: future.result(5)
            self.assertEqual(error.exception.status, 4)
        self.assertEqual([r['task'] for r in cancelled.records], [0])
        self.save('cancelled', cancelled)

    def test_failure_overflow_reentry_and_following_capture(self):
        pool = self.pool
        with self.assertRaises(PoolError), pool.trace() as failed:
            pool.prepare_sequence([self.callback(lambda: 17), self.callback(lambda: 0)])()
        self.assertEqual(len(failed.records), 1)
        self.assertEqual(failed.records[0]['status'], 17)
        calls = [self.callback(lambda: 0) for _ in range(7)]
        with pool.trace(capacity=2) as limited:
            pool.prepare(calls)()
        self.assertEqual((limited.summary['count'], limited.summary['dropped']), (2, 5))
        self.assertTrue(limited.report['otherData']['truncated'])
        with pool.trace() as following:
            call = self.callback(lambda: 0 if pool._handle.aks_pool_trace_begin(pool._pointer, 1) == 6 else 94)
            pool.prepare([call])()
        self.assertEqual(following.summary['count'], 1)
        self.save('failed', failed)
        self.save('overflow', limited)

    def test_compact_grid_logical_ids_and_actual_native_dispatch(self):
        for backend in ('llvm', 'c'):
            x = np.arange(5, dtype='f4')
            with jit(grid_value, backend=backend, pool=self.pool) as function:
                compiled = function[8].compile(x)
                with compiled.prepare(x) as call, self.pool.trace() as capture:
                    result = call()
                    np.testing.assert_array_equal(result, x[None] + np.arange(8)[:, None])
                self.assertEqual(sorted(r['task'] for r in capture.records), list(range(8)))
                self.assertEqual(capture.summary['submissions'], 1)
                self.save(backend + '-grid', capture)


if __name__ == '__main__': unittest.main()
