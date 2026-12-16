from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.pool import NativePool, PoolError
from aks.runtime import PreparedCall


class DispatchTests(unittest.TestCase):
    def test_invalid_dispatch_before_preparation(self):
        from test_prepared_batch import PreparedBatchTests
        fixture = PreparedBatchTests()
        pool, state = fixture.pool()
        self.addCleanup(fixture.doCleanups)
        for method in (pool.prepare, pool.prepare_sequence, pool.prepare_stages):
            with self.assertRaisesRegex(ValueError, 'dispatch'): method([], dispatch='unchecked')
        self.assertEqual(state['runs'], [])

    def test_bridge_failures_and_locks(self):
        from test_prepared_batch import PreparedBatchTests
        fixture = PreparedBatchTests()
        pool, _ = fixture.pool()
        self.addCleanup(fixture.doCleanups)
        batch = pool.prepare([fixture.call()])
        seen = []
        batch._native_dispatch = tuple(lambda i=i: seen.append(i) for i in range(3))
        with patch.object(batch, '_dispatch', side_effect=AssertionError('ctypes dispatch')):
            for policy in ('static', 'dynamic', 'caller'): batch(policy=policy)
        self.assertEqual(seen, [0, 1, 2])
        for status, failed in ((3, 1), (4, (1 << 64) - 1), (8, 0)):
            batch._native_dispatch = (lambda: (status, 1, failed, -37),) * 3
            with self.assertRaises(PoolError) as error: batch()
            self.assertEqual((error.exception.status, error.exception.completed,
                error.exception.failed_task, error.exception.task_status),
                (status, 1, None if failed == (1 << 64) - 1 else failed, -37))
            self.assertEqual(pool._borrowed, 0)
            self.assertTrue(all(not lock.locked() for lock in batch._claim_locks))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeDispatchTests(unittest.TestCase):
    def test_compiled_scope_is_not_automatically_enabled(self):
        if type(self) is not NativeDispatchTests:
            self.skipTest('experimental subclass explicitly enables compiled replay')
        for method in (self.pool.prepare, self.pool.prepare_sequence, self.pool.prepare_stages):
            self.assertIsNone(method([], dispatch='native')._native_replay)

    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=cls.temp.name)
        cls.pool = NativePool(2, compiler=cls.compiler)
        source = Path(__file__).with_name('dispatch_probe.cpp')
        library = Path(cls.temp.name) / 'dispatch-probe.so'
        command = [cls.compiler.identity['compiler'], *cls.compiler.toolchain.flags,
            '-std=c++17', '-O2', '-shared', '-fPIC', '-pthread', str(source), '-lstdc++', '-o', str(library)]
        gcc = os.environ.get('AKS_GCC_ROOT')
        if gcc: command.append('-Wl,-rpath,' + str(Path(gcc) / 'lib64'))
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
        cls.probe = ctypes.CDLL(str(library))
        for name in ('reset_probe', 'release_probe', 'is_entered', 'mark_count'):
            getattr(cls.probe, name).argtypes = []
            getattr(cls.probe, name).restype = ctypes.c_int if name in ('is_entered', 'mark_count') else None
        x = input_tensor('x', (17,))
        cls.executables = {backend: cls.compiler.build(Kernel('dispatch_add', x + 1), backend=backend)
                           for backend in ('llvm', 'c')}

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temp.cleanup()

    def task(self, name):
        function = getattr(self.probe, name)
        executable = SimpleNamespace(_call=function, _check_target=lambda _: None, _library=self.probe)
        return PreparedCall(executable, [], [], np.empty(0, np.uint8))

    def test_policies_sequences_and_stages(self):
        for executable in self.executables.values():
            for checks in ('python', 'native'):
                value = np.arange(17, dtype=np.float32)[::-1]
                calls = [executable.prepare(x=value) for _ in range(3)]
                batch = self.pool.prepare(calls, buffer_checks=checks, dispatch='native')
                self.assertEqual(batch.dispatch, 'native')
                with self.assertRaises(AttributeError): batch.dispatch = 'ctypes'
                for policy in ('static', 'dynamic', 'caller'):
                    for output in batch(policy=policy): np.testing.assert_array_equal(output[0], value + 1)
                first = executable.prepare(x=value)
                second = executable.prepare(x=first.outputs[0])
                third = executable.prepare(x=second.outputs[0], outputs=second.outputs)
                plans = [self.pool.prepare_sequence([first, second, third], buffer_checks=checks, dispatch='native'),
                    self.pool.prepare_stages([[first], [], [second, third]], policies=['dynamic', 'static', 'caller'],
                        buffer_checks=checks, dispatch='native')]
                for plan in plans:
                    for step in range(3):
                        value[:] = step
                        np.testing.assert_array_equal(plan()[-1][0], step + 3)
                for method in (self.pool.prepare, self.pool.prepare_sequence, self.pool.prepare_stages):
                    self.assertEqual(method([], buffer_checks=checks, dispatch='native')(), ())

    def test_metadata_target_claim_and_fork_rejections(self):
        executable = self.executables['llvm']
        for checks in ('python', 'native'):
            value = np.ones(17, np.float32)
            call = executable.prepare(x=value)
            plan = self.pool.prepare_sequence([call], buffer_checks=checks, dispatch='native')
            call.outputs[0][:] = -10
            value.shape = (1, 17)
            with self.assertRaisesRegex(ValueError, 'metadata'): plan()
            np.testing.assert_array_equal(call.outputs[0], -10)
            value.shape = (17,)
            with patch.object(executable, '_check_target', side_effect=ValueError('wrong target')):
                with self.assertRaisesRegex(ValueError, 'wrong target'): plan()
            with call._claim():
                with self.assertRaisesRegex(RuntimeError, 'already in use'): plan()
            original = self.pool._pid
            with plan._claim():
                self.pool._pid = original + 1
                try:
                    with self.assertRaises(PoolError) as error: plan()
                    self.assertEqual(error.exception.status, 7)
                finally: self.pool._pid = original
            plan()
            np.testing.assert_array_equal(call.outputs[0], 2)

    def test_failure_index_and_recovery(self):
        first, fail, last = self.task('mark_task'), self.task('fail_task'), self.task('mark_task')
        for plan in (self.pool.prepare_sequence([first, fail, last], dispatch='native'),
                     self.pool.prepare_stages([[first], [fail], [last]], policies=['caller'] * 3, dispatch='native')):
            self.probe.reset_probe()
            with self.assertRaises(PoolError) as error: plan()
            self.assertEqual((error.exception.status, error.exception.completed,
                error.exception.failed_task, error.exception.task_status), (3, 1, 1, -37))
            self.assertEqual(self.probe.mark_count(), 1)
            self.assertTrue(all(not lock.locked() for lock in plan._claim_locks))
            self.pool.prepare_sequence([first, last], dispatch='native')()
            self.assertEqual(self.probe.mark_count(), 3)

    def _wait_entered(self):
        deadline = time.monotonic() + 2
        while not self.probe.is_entered() and time.monotonic() < deadline: time.sleep(.001)
        self.assertTrue(self.probe.is_entered(), 'native entry was not reached while the main thread could run')

    def test_cancel_releases_gil_and_stops_later_tasks(self):
        for staged in (False, True):
            self.probe.reset_probe()
            calls = [self.task('hold_task'), self.task('mark_task')]
            plan = (self.pool.prepare_stages([[calls[0]], [calls[1]]], policies=['caller'] * 2, dispatch='native')
                    if staged else self.pool.prepare_sequence(calls, dispatch='native'))
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(plan)
                try:
                    self._wait_entered()
                    self.assertTrue(self.pool.cancel())
                finally: self.probe.release_probe()
                with self.assertRaises(PoolError) as error: future.result(timeout=3)
                self.assertEqual(error.exception.status, 4)
                self.assertEqual(error.exception.completed, 1)
                self.assertIsNone(error.exception.failed_task)
            self.assertEqual(self.probe.mark_count(), 0)
            self.assertEqual(self.pool._borrowed, 0)
            self.pool.prepare_sequence([calls[1]], dispatch='native')()
            self.assertEqual(self.probe.mark_count(), 1)

    def test_close_waits_and_rejects_replay(self):
        self.probe.reset_probe()
        with NativePool(2, compiler=self.compiler) as pool:
            plan = pool.prepare_sequence([self.task('hold_task')], dispatch='native')
            with ThreadPoolExecutor(max_workers=2) as executor:
                run = executor.submit(plan)
                try:
                    self._wait_entered()
                    close = executor.submit(pool.close)
                    deadline = time.monotonic() + 2
                    while not pool._closing and time.monotonic() < deadline: time.sleep(.001)
                    self.assertTrue(pool._closing)
                    self.assertFalse(close.done())
                    with self.assertRaisesRegex(RuntimeError, 'closed'): plan()
                finally: self.probe.release_probe()
                run.result(timeout=3)
                close.result(timeout=3)
            with self.assertRaisesRegex(RuntimeError, 'closed'): plan()

    def test_concurrent_plans_and_owner_lifetimes(self):
        executable = self.executables['llvm']
        plans = [self.pool.prepare_sequence([executable.prepare(x=np.full(17, i, np.float32))],
                    dispatch='native', buffer_checks='native') for i in range(8)]
        def run(i):
            for _ in range(5): np.testing.assert_array_equal(plans[i]()[0][0], i + 1)
        with ThreadPoolExecutor(max_workers=4) as executor: list(executor.map(run, range(len(plans))))
        value = np.ones(17, np.float32)
        call = executable.prepare(x=value)
        plan = self.pool.prepare_stages([[call]], dispatch='native')
        refs = [weakref.ref(item) for item in (value, call, plan._tasks)]
        bridge = plan._native_dispatch
        del value, call, plan
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        del bridge
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires SME')
    def test_sme_both_backends(self):
        a, b = input_tensor('a', (17, 13)), input_tensor('b', (13, 19))
        av = np.arange(221, dtype=np.float32).reshape(17, 13) / 100
        bv = np.arange(247, dtype=np.float32).reshape(13, 19) / 100
        for backend in ('llvm', 'c'):
            executable = self.compiler.build(Kernel('dispatch_sme', a @ b), backend=backend,
                schedule=Schedule(matrix_engine='sme', tile=(16, 32, 32)))
            call = executable.prepare(a=av, b=bv)
            plan = self.pool.prepare_sequence([call], buffer_checks='native', dispatch='native')
            np.testing.assert_allclose(plan()[0][0], av.astype(np.float64) @ bv.astype(np.float64), rtol=1e-5)


if __name__ == '__main__': unittest.main()
