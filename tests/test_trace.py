import gc
import json
import os
import threading
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import AsyncExecutionError, AsyncRuntime, jit
from aks.async_runtime import CompletionEvent, TransferRun
from aks.pool import NativePool
from aks.trace import async_trace
from tests import test_async_runtime as async_tests


def traced_projection(x, w):
    return ((x + 1) @ w).relu()


class TraceConversionTests(unittest.TestCase):
    def event(self, index=0, lane='copy', submitted=1000, start=1100, finish=1300,
              state='succeeded', dependencies=(), owner=None):
        event = CompletionEvent(threading.Condition(), owner or self.owner, index, lane, dependencies, 16)
        event._submitted, event._started, event._finished = submitted, start, finish
        event._state = state
        return event

    def setUp(self): self.owner = object()

    def test_exact_relative_time_flows_queue_and_overlap(self):
        first = self.event()
        compute = self.event(1, 'compute', 1050, 1300, 1800, dependencies=(first,))
        second = self.event(2, 'copy', 1070, 1400, 2000, dependencies=(first,))
        run = TransferRun(((0, 'input:0', first), (0, 'compute', compute), (1, 'input:0', second)), True)
        result = async_trace(run)
        info = result['otherData']
        self.assertEqual(info['summary']['lane_execution_ns'], dict(copy=800, compute=500))
        self.assertEqual(info['summary']['copy_compute_overlap_ns'], 400)
        self.assertEqual(info['summary']['summed_queue_wait_ns'], 680)
        self.assertEqual(info['summary']['selected_span_ns'], 1000)
        work = [r for r in result['traceEvents'] if r['ph'] == 'X']
        self.assertEqual([(r['ts'], r['dur']) for r in work], [(.1, .2), (.3, .5), (.4, .6)])
        self.assertEqual(work[0]['args']['role'], 'input:0')
        self.assertEqual(len([r for r in result['traceEvents'] if r['ph'] == 's']), 2)
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_partial_selection_external_dependency(self):
        parent = self.event()
        child = self.event(1, 'compute', 1200, 1300, 1400, dependencies=(parent,))
        result = async_trace((child,))
        self.assertEqual(result['otherData']['external_dependencies'], [dict(source=0, destination=1)])
        self.assertFalse(any(r['ph'] == 's' for r in result['traceEvents']))

    def test_failed_and_cancelled_do_not_fabricate_execution(self):
        failed = self.event(state='failed')
        failed._error = 'runtime assertion'
        cancelled = self.event(1, start=None, finish=1400, state='cancelled', dependencies=(failed,))
        result = async_trace((failed, cancelled))
        self.assertEqual(result['otherData']['summary']['states'], dict(succeeded=0, failed=1, cancelled=1))
        self.assertEqual(len([r for r in result['traceEvents'] if r['ph'] == 'X']), 1)
        self.assertEqual(len([r for r in result['traceEvents'] if r['ph'] == 'i']), 1)

    def test_empty_fork_mixed_owners_and_duplicate_rejected(self):
        self.assertEqual(async_trace(())['otherData']['summary']['selected_span_ns'], 0)
        event = self.event()
        with self.assertRaisesRegex(ValueError, 'duplicate'): async_trace((event, event))
        with self.assertRaisesRegex(ValueError, 'same asynchronous'):
            async_trace((event, self.event(1, owner=object())))
        with self.assertRaises(TypeError): async_trace((event.record,))
        with patch('os.getpid', return_value=-1):
            with self.assertRaisesRegex(RuntimeError, 'after fork'): async_trace((event,))

    def test_inconsistent_or_pending_records_rejected(self):
        for values in (dict(state='running'), dict(finish=None), dict(start=999),
                       dict(finish=1000), dict(start=None), dict(state='cancelled'), dict(lane='other')):
            with self.subTest(values=values), self.assertRaises(ValueError): async_trace((self.event(**values),))
        first = self.event()
        with self.assertRaisesRegex(ValueError, 'serial service'):
            async_trace((first, self.event(1, start=1200)))
        with self.assertRaisesRegex(ValueError, 'dependency completion'):
            async_trace((first, self.event(1, 'compute', start=1200, dependencies=(first,))))
        with self.assertRaisesRegex(ValueError, 'dependency index'):
            async_trace((self.event(0, dependencies=(first,)),))


class LiveTraceTests(unittest.TestCase):
    setUp = async_tests.AsyncRuntimeTests.setUp
    runtime = async_tests.AsyncRuntimeTests.runtime
    blocker = async_tests.AsyncRuntimeTests.blocker

    def test_actual_threaded_timestamps_and_nonretention(self):
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        source, result = np.arange(32, dtype='f4'), np.zeros(32, dtype='f4')
        refs = weakref.ref(source), weakref.ref(result)
        event = runtime.copy(source, result)
        event.wait(3)
        self.assertFalse(gate.done)
        with self.assertRaisesRegex(ValueError, 'completed'): async_trace((gate, event))
        release.set()
        gate.wait(3)
        trace = async_trace((gate, event))
        self.assertGreater(trace['otherData']['summary']['copy_compute_overlap_ns'], 0)
        np.testing.assert_array_equal(source, result)
        del source, result
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))

    def test_runtime_failure_and_drain(self):
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        source, result = np.ones(8), np.zeros(8)
        failed = runtime.copy(source, result, after=(gate,))
        cancelled = runtime.copy(result, np.zeros(8), after=(failed,))
        source.shape = (2, 4)
        release.set()
        with self.assertRaises(AsyncExecutionError): runtime.synchronize(3)
        trace = async_trace((gate, failed, cancelled))
        self.assertEqual(trace['otherData']['summary']['states'], dict(succeeded=1, failed=1, cancelled=1))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeTraceTests(unittest.TestCase):
    def test_real_copy_compiled_compute_writeback(self):
        cpus = sorted(os.sched_getaffinity(0))[:4]
        self.assertEqual(len(cpus), 4)
        x = np.arange(35, dtype='f4').reshape(5, 7) / 8
        w = np.arange(21, dtype='f4').reshape(7, 3) / 16
        expected = np.maximum((x.astype('f8') + 1) @ w.astype('f8'), 0)
        for backend in ('llvm', 'c'):
            staging, result = np.zeros_like(x), np.empty((5, 3), 'f4')
            with NativePool(2, cpus=cpus[2:]) as pool, jit(traced_projection, backend=backend, pool=pool) as function, \
                    AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1]) as runtime:
                with function.prepare(staging, w) as call:
                    first = runtime.copy(x, staging)
                    compute = runtime.submit(call)
                    last = runtime.copy(call.outputs, result)
                    last.wait(30)
                    trace = async_trace((first, compute, last))
                    np.testing.assert_allclose(result, expected, rtol=3e-5, atol=3e-5)
                    self.assertEqual(trace['otherData']['summary']['states']['succeeded'], 3)
                    self.assertEqual([r['ph'] for r in trace['traceEvents']].count('X'), 3)
                    self.assertTrue(trace['otherData']['summary']['lane_execution_ns']['compute'] > 0)
                    self.assertEqual(trace['otherData']['external_dependencies'], [])


if __name__ == '__main__': unittest.main()
