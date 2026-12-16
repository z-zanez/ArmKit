from concurrent.futures import ThreadPoolExecutor
import gc
import os
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import Schedule
from aks.parallel import ParallelExecutable
from aks.pool import NativePool, PoolError
from aks.runtime import PreparedCall
import test_native_dispatch as probes


class ProbeExecutable:
    def __init__(self, function, library):
        self._call, self._library = function, library

    def _check_target(self, target=None): pass


class ManagedBridgeFixtureTests(unittest.TestCase):
    def test_probe_executables_have_artifact_identity(self):
        first, second = ProbeExecutable(None, None), ProbeExecutable(None, None)
        self.assertEqual(list(dict.fromkeys((first, second, first))), [first, second])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class ManagedBridgeLifetimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        probes.NativeDispatchTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        probes.NativeDispatchTests.tearDownClass.__func__(cls)

    def task(self, name):
        executable = ProbeExecutable(getattr(self.probe, name), self.probe)
        return PreparedCall(executable, [], [], np.empty(0, np.uint8))

    _wait_entered = probes.NativeDispatchTests._wait_entered

    def managed(self, calls, pool=None):
        pool = pool or self.pool
        executable = ParallelExecutable.__new__(ParallelExecutable)
        executable.schedule = Schedule(threads=len(pool.cpus), task_policy='caller')
        executable.children, executable.pool = tuple(c.executable for c in calls), pool
        prepared = SimpleNamespace(_guard=PreparedCall(executable, [], [], np.empty(0, np.uint8)),
                                   _batch=pool.prepare(calls))
        with patch.object(ParallelExecutable, 'prepare', return_value=prepared):
            return executable.prepare_launch(buffer_checks='native', dispatch='native')

    def test_failure_index_and_recovery(self):
        self.probe.reset_probe()
        launch = self.managed([self.task('mark_task'), self.task('fail_task'), self.task('mark_task')])
        with self.assertRaises(PoolError) as error: launch()
        self.assertEqual((error.exception.status, error.exception.completed,
                          error.exception.failed_task, error.exception.task_status), (3, 1, 1, -37))
        self.assertEqual(self.probe.mark_count(), 1)
        self.assertFalse(launch._guard._lock.locked())
        self.assertEqual(self.pool._borrowed, 0)
        self.managed([self.task('mark_task')])()
        self.assertEqual(self.probe.mark_count(), 2)

    def test_cancel_releases_gil_and_rejects_concurrent_replay(self):
        self.probe.reset_probe()
        launch = self.managed([self.task('hold_task'), self.task('mark_task')])
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(launch)
            try:
                self._wait_entered()
                with self.assertRaisesRegex(RuntimeError, 'already in use'): launch()
                self.assertEqual(self.pool._borrowed, 1)
                self.assertTrue(self.pool.cancel())
            finally: self.probe.release_probe()
            with self.assertRaises(PoolError) as error: future.result(timeout=3)
        self.assertEqual((error.exception.status, error.exception.completed, error.exception.failed_task), (4, 1, None))
        self.assertEqual(self.probe.mark_count(), 0)
        self.assertEqual(self.pool._borrowed, 0)
        self.assertFalse(launch._guard._lock.locked())

    def test_close_waits_for_native_return(self):
        self.probe.reset_probe()
        with NativePool(2, compiler=self.compiler) as pool:
            launch = self.managed([self.task('hold_task')], pool)
            with ThreadPoolExecutor(max_workers=2) as executor:
                run = executor.submit(launch)
                try:
                    self._wait_entered()
                    close = executor.submit(pool.close)
                    deadline = time.monotonic() + 2
                    while not pool._closing and time.monotonic() < deadline: time.sleep(.001)
                    self.assertTrue(pool._closing)
                    self.assertFalse(close.done())
                    with self.assertRaisesRegex(RuntimeError, 'closed'): launch()
                finally: self.probe.release_probe()
                run.result(timeout=3)
                close.result(timeout=3)
            with self.assertRaisesRegex(RuntimeError, 'closed'): launch()

    def test_bridge_retains_and_releases_parents_children_and_libraries(self):
        executable = self.executables['llvm']
        array = np.ones(17, np.float32)
        call = executable.prepare(x=array)
        launch = self.managed([call])
        refs = [weakref.ref(value) for value in (array, call, launch._guard, launch._batch)]
        bridge = launch._native_dispatch
        del array, call, launch
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        del bridge
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
