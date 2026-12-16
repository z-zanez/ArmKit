import unittest
from unittest.mock import patch

import numpy as np

from aks import AsyncExecutionError
from aks.async_runtime import CompletionEvent
import test_async_runtime as async_tests


def forbidden_public_query(event):
    raise AssertionError('runtime queried public done while already holding its condition')


class AsyncEventStateTests(unittest.TestCase):
    setUp = async_tests.AsyncRuntimeTests.setUp
    runtime = async_tests.AsyncRuntimeTests.runtime
    blocker = async_tests.AsyncRuntimeTests.blocker

    def test_submission_worker_and_wait_use_locked_state(self):
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        source, middle, target = np.arange(16, dtype=np.int64), np.zeros(16, np.int64), np.zeros(16, np.int64)
        with patch.object(CompletionEvent, 'done', property(forbidden_public_query)):
            first = runtime.copy(source, middle, after=(gate,))
            second = runtime.copy(middle, target, after=(first,))
            with self.assertRaises(TimeoutError): second.wait(0)
            release.set()
            second.wait(3)
            runtime.synchronize(3)
        self.assertTrue(first.done and second.done)
        np.testing.assert_array_equal(target, source)

    def test_cancel_still_poison_and_drains(self):
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        source, target = np.ones(8), np.full(8, -1.)
        with patch.object(CompletionEvent, 'done', property(forbidden_public_query)):
            event = runtime.copy(source, target, after=(gate,))
            self.assertTrue(event.cancel())
            with self.assertRaises(AsyncExecutionError): event.wait(3)
            release.set()
            gate.wait(3)
            with self.assertRaises(AsyncExecutionError): runtime.synchronize(3)
            with self.assertRaises(AsyncExecutionError): runtime.copy(source, target)
        np.testing.assert_array_equal(target, -1)

    def test_public_event_queries_preserve_fork_checks(self):
        runtime = self.runtime()
        event = runtime.copy(np.ones(8), np.zeros(8))
        event.wait(3)
        with patch('aks.async_runtime.os.getpid', return_value=-1):
            for query in (lambda: event.done, lambda: event.record, event.cancel, event.wait):
                with self.assertRaisesRegex(RuntimeError, 'after fork'): query()
        self.assertTrue(event.done)


if __name__ == '__main__': unittest.main()
