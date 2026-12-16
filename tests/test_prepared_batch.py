from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import os
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.pool import NativePool, PoolError, _Result, validate_batch
from aks.runtime import Executable, PreparedCall


CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)


class PreparedBatchTests(unittest.TestCase):
    def test_replay_avoids_generator_scopes_and_releases_on_dispatch_exception(self):
        pool, state = self.pool()
        batch = pool.prepare([self.call()])
        with patch.object(pool, '_borrow', side_effect=AssertionError('generator borrow')), \
                patch.object(batch, '_claim_all', side_effect=AssertionError('generator claims')):
            batch()
            with patch.object(batch, '_dispatch', side_effect=RuntimeError('dispatch exception')):
                with self.assertRaisesRegex(RuntimeError, 'dispatch exception'): batch()
            self.assertEqual(pool._borrowed, 0)
            self.assertTrue(all(not lock.locked() for lock in batch._claim_locks))
            batch()
        self.assertEqual(len(state['runs']), 2)

    def test_borrow_notifies_only_last_return_during_close(self):
        pool, _ = self.pool()
        with patch.object(pool._condition, 'notify_all', wraps=pool._condition.notify_all) as notify:
            with pool._borrow(): pass
            notify.assert_not_called()
            pool._acquire_borrow()
            pool._acquire_borrow()
            pool._closing = True
            with self.assertRaisesRegex(RuntimeError, 'closed'): pool._acquire_borrow()
            pool._release_borrow()
            notify.assert_not_called()
            pool._release_borrow()
            notify.assert_called_once_with()
        self.assertEqual(pool._borrowed, 0)

    def test_multiple_closers_wait_for_last_borrow(self):
        pool, _ = self.pool()
        pool._acquire_borrow()
        pool._acquire_borrow()
        closed = [threading.Event(), threading.Event()]
        waiters_ready = threading.Event()
        original_wait = pool._condition.wait
        waiting = []
        def wait(timeout=None):
            waiting.append(threading.get_ident())
            if len(set(waiting)) == 2: waiters_ready.set()
            return original_wait(timeout)
        def close(event):
            pool.close()
            event.set()
        threads = [threading.Thread(target=close, args=(event,)) for event in closed]
        with patch.object(pool._condition, 'wait', side_effect=wait):
            for thread in threads: thread.start()
            try:
                self.assertTrue(waiters_ready.wait(2))
                pool._release_borrow()
                self.assertFalse(any(event.is_set() for event in closed))
            finally:
                while pool._borrowed: pool._release_borrow()
                for thread in threads: thread.join(3)
        self.assertTrue(all(event.is_set() for event in closed))
        self.assertFalse(any(thread.is_alive() for thread in threads))

    def test_partial_claim_failure_releases_only_acquired_locks(self):
        pool, state = self.pool()
        calls = [self.call() for _ in range(5)]
        batch = pool.prepare(calls)
        for blocked in calls:
            with blocked._claim():
                with self.assertRaisesRegex(RuntimeError, 'already in use'): batch()
                self.assertTrue(blocked._lock.locked())
                self.assertFalse(batch._lock.locked())
                self.assertTrue(all(not call._lock.locked() for call in calls if call is not blocked))
            batch()
        self.assertEqual(len(state['runs']), len(calls))

    def test_target_and_metadata_errors_release_all_claims(self):
        pool, state = self.pool()
        calls = [self.call() for _ in range(3)]
        batch = pool.prepare(calls)
        original = calls[1].executable._check_target
        def reject(_): raise ValueError('target changed')
        calls[1].executable._check_target = reject
        with self.assertRaisesRegex(ValueError, 'target changed'): batch()
        self.assertTrue(all(not lock.locked() for lock in batch._claim_locks))
        calls[1].executable._check_target = original
        calls[2].outputs[0].flags.writeable = False
        with self.assertRaisesRegex(ValueError, 'metadata changed'): batch()
        self.assertTrue(all(not lock.locked() for lock in batch._claim_locks))
        calls[2].outputs[0].flags.writeable = True
        batch()
        self.assertEqual(len(state['runs']), 1)

    def test_caller_dispatch_code(self):
        pool, state = self.pool()
        calls = [self.call()]
        pool.run(calls, policy='caller')
        pool.prepare(calls)(policy='caller')
        self.assertEqual([run[2] for run in state['runs']], [2, 2])

    def pool(self):
        pool = NativePool.__new__(NativePool)
        pool._pid, pool._pointer = os.getpid(), ctypes.c_void_p(1)
        pool._condition, pool._borrowed, pool._closing = threading.Condition(), 0, False
        pool.target = Target('test-target')
        state = {'runs': [], 'status': 0}
        def run(pointer, tasks, count, policy, output):
            state['runs'].append((ctypes.addressof(tasks), count, policy))
            if 'wait' in state: state['wait']()
            result = ctypes.cast(output, ctypes.POINTER(_Result)).contents
            result.completed = count if not state['status'] else 0
            result.failed_task, result.task_status = 0, -17
            return state['status']
        pool._handle = SimpleNamespace(aks_pool_run=run, aks_pool_destroy=lambda _: 0)
        self.addCleanup(pool.close)
        return pool, state

    @staticmethod
    def call(inputs=None, outputs=None, executable=None):
        executable = executable or SimpleNamespace(_check_target=lambda target: None,
            _call=CALLBACK(lambda *_: 0))
        return PreparedCall(executable, [np.ones(16, np.float32)] if inputs is None else inputs,
                            [np.zeros(16, np.float32)] if outputs is None else outputs,
                            np.empty(8, np.float32))

    def test_alias_proof_and_descriptors_are_reused(self):
        pool, state = self.pool()
        calls = [self.call() for _ in range(4)]
        with patch('aks.pool.validate_batch', wraps=validate_batch) as validate:
            batch = pool.prepare(calls)
            with patch('aks.pool.np.shares_memory', side_effect=AssertionError('repeated alias check')):
                self.assertIs(batch(), batch.outputs)
                self.assertIs(batch(policy='static'), batch.outputs)
            self.assertEqual(validate.call_count, 1)
        self.assertEqual(state['runs'][0][0], state['runs'][1][0])
        self.assertEqual([run[2] for run in state['runs']], [True, False])
        calls.clear()
        self.assertEqual(len(batch.calls), 4)
        for name in ('pool', 'calls', 'outputs'):
            with self.assertRaises(AttributeError): setattr(batch, name, ())

    def test_signature_preserves_every_metadata_field(self):
        values = np.arange(64, dtype=np.float32).reshape(8, 8)
        readonly = values.copy()
        readonly.flags.writeable = False
        unaligned = np.ndarray((8,), dtype=np.float32, buffer=np.zeros(33, np.uint8), offset=1)
        for array in (values, values.T, values[::-1], values[:0], readonly, unaligned,
                      np.array(3, np.float32), values.view(np.int32)):
            self.assertEqual(PreparedCall._signature(array),
                (array.ctypes.data, array.shape, array.strides, array.dtype.str,
                 array.flags.writeable, array.flags.aligned))

    def test_raw_workspace_rejects_object_references(self):
        x = input_tensor('x', (16,))
        executable = SimpleNamespace(kernel=Kernel('workspace_types', x + 1), workspace_bytes=16,
                                     _check_target=lambda: None)
        inputs = {'x': np.ones(16, np.float32)}
        for dtype in (object, [('value', object), ('count', 'i4')]):
            with self.assertRaisesRegex(ValueError, 'object-free'):
                Executable._prepare_buffers(executable, inputs, None, np.empty(16, dtype=dtype))
        for dtype in (np.uint8, np.float32, [('value', 'f4'), ('count', 'i4')]):
            workspace = np.empty(16, dtype=dtype)
            self.assertIs(Executable._prepare_buffers(executable, inputs, None, workspace)[2], workspace)

    def test_shared_buffers_and_targets_checked_once(self):
        pool, state = self.pool()
        checks = []
        executable = SimpleNamespace(_check_target=lambda target: checks.append(target),
                                     _call=CALLBACK(lambda *_: 0))
        shared = np.ones(16, np.float32)
        batch = pool.prepare([self.call([shared], executable=executable) for _ in range(8)])
        self.assertEqual(len(batch._buffers), 17)
        checks.clear()
        batch()
        self.assertEqual(checks, [pool.target])

    def test_changed_metadata_prevents_native_dispatch(self):
        pool, state = self.pool()
        call = self.call()
        batch = pool.prepare([call])
        for array in (call.inputs[0], call.outputs[0], call.workspace):
            array.flags.writeable = False
            with self.assertRaisesRegex(ValueError, 'metadata changed'): batch()
            array.flags.writeable = True
            array.dtype = np.int32
            with self.assertRaisesRegex(ValueError, 'metadata changed'): batch()
            array.dtype = np.float32
        call.inputs[0].shape = (4, 4)
        with self.assertRaises(ValueError): batch()
        call.inputs[0].shape = (16,)
        self.assertEqual(state['runs'], [])
        batch()
        self.assertEqual(len(state['runs']), 1)

    def test_dependency_stale_call_and_wrong_policy_rejected(self):
        pool, state = self.pool()
        first = self.call()
        second = self.call(first.outputs)
        with self.assertRaises(ValueError): pool.prepare([first, second])
        with self.assertRaises(ValueError): pool.prepare([first, first])
        with self.assertRaises(TypeError): pool.prepare([object()])
        batch = pool.prepare([first])
        with self.assertRaises(ValueError): batch(policy='random')
        first.inputs[0].shape = (4, 4)
        with self.assertRaises(ValueError): pool.prepare([first])
        self.assertEqual(state['runs'], [])

    def test_lifetimes_close_and_empty_batch(self):
        pool, state = self.pool()
        call = self.call()
        reference = weakref.ref(call.inputs[0])
        batch = pool.prepare([call])
        del call
        gc.collect()
        self.assertIsNotNone(reference())
        batch()
        del batch
        gc.collect()
        self.assertIsNone(reference())
        empty = pool.prepare([])
        self.assertEqual(empty(), ())
        pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): empty()
        with self.assertRaisesRegex(RuntimeError, 'closed'): pool.prepare([])

    def test_claims_failure_recovery_and_fork_guard(self):
        pool, state = self.pool()
        call = self.call()
        batch = pool.prepare([call])
        with call._claim():
            with self.assertRaises(RuntimeError): batch()
            with self.assertRaises(RuntimeError): pool.prepare([call])
        with batch._claim():
            with self.assertRaises(RuntimeError): batch()
            original = pool._pid
            pool._pid += 1
            try:
                with self.assertRaises(PoolError) as error: batch()
                self.assertEqual(error.exception.status, 7)
            finally: pool._pid = original
        for status in (3, 4):
            state['status'] = status
            with self.assertRaises(PoolError) as error: batch()
            self.assertEqual(error.exception.status, status)
        state['status'] = 0
        batch()
        self.assertEqual(pool._borrowed, 0)

    def test_close_waits_for_reusable_execution(self):
        pool, state = self.pool()
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()
        state['wait'] = lambda: (entered.set(), release.wait(3))
        batch = pool.prepare([self.call()])
        worker = threading.Thread(target=batch)
        worker.start()
        self.assertTrue(entered.wait(2))
        closer = threading.Thread(target=lambda: (pool.close(), closed.set()))
        closer.start()
        try:
            self.assertFalse(closed.wait(.05))
            with self.assertRaises(RuntimeError): batch()
        finally:
            release.set()
            worker.join(3)
            closer.join(3)
        self.assertFalse(worker.is_alive() or closer.is_alive())
        self.assertTrue(closed.is_set())


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativePreparedBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=cls.temp.name)
        cls.pool = NativePool(2, compiler=cls.compiler)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temp.cleanup()

    def test_repeated_mutation_and_policies(self):
        x = input_tensor('x', (31,))
        values = np.arange(31, dtype=np.float32)[::-1]
        for backend in ('llvm', 'c'):
            executable = self.compiler.build(Kernel('reusable_pool', x * 3 + 1), backend=backend)
            batch = self.pool.prepare([executable.prepare(x=values) for _ in range(7)])
            for step in range(20):
                values[:] = np.arange(31) + step
                for output in batch(policy='static' if step % 2 else 'dynamic'):
                    np.testing.assert_array_equal(output[0], values * 3 + 1)
            batch.calls[0].outputs[0].flags.writeable = False
            with self.assertRaises(ValueError): batch()
            batch.calls[0].outputs[0].flags.writeable = True
            batch()

    def test_concurrent_distinct_batches(self):
        x = input_tensor('x', (63,))
        executable = self.compiler.build(Kernel('reusable_concurrent', x + 2))
        batches = [self.pool.prepare([executable.prepare(x=np.full(63, index, np.float32)) for _ in range(3)])
                   for index in range(12)]
        def run(index):
            for _ in range(5):
                for output in batches[index](): np.testing.assert_array_equal(output[0], index + 2)
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(run, range(len(batches))))

    def test_cached_inplace_and_empty(self):
        x = input_tensor('x', (8,))
        executable = self.compiler.build(Kernel('reusable_inplace', x + 1))
        values = np.zeros(32, np.float32)
        calls = [executable.prepare(x=values[i:i + 8], outputs=[values[i:i + 8]]) for i in range(0, 32, 8)]
        batch = self.pool.prepare(calls)
        for _ in range(5): batch()
        np.testing.assert_array_equal(values, 5)
        self.assertEqual(self.pool.prepare([])(), ())

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires SVE worker vector state')
    def test_replay_uses_worker_not_submitter_vector_state(self):
        x = input_tensor('x', (31,))
        executable = self.compiler.build(Kernel('worker_vector_state', x * 2), pool=self.pool,
            schedule=Schedule(threads=2, matrix_engine='sve', tile=(1, self.pool.target.sve_bits // 16, 1)))
        values = np.arange(31, dtype=np.float32)
        prepared = executable.prepare(x=values)
        managed = executable.prepare_launch(x=values)
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
        libc.prctl.restype = ctypes.c_int
        original = libc.prctl(51, 0, 0, 0, 0)
        self.assertGreater(original, 0)
        changed = 16 if original & 65535 != 16 else 32
        try:
            self.assertEqual(libc.prctl(50, changed, 0, 0, 0) & 65535, changed)
            self.assertNotEqual(Target.host().sve_bits, self.pool.target.sve_bits)
            with self.assertRaises(ValueError): prepared.tasks[0]()
            np.testing.assert_array_equal(prepared()[0], values * 2)
            np.testing.assert_array_equal(managed()[0], values * 2)
            self.assertTrue(all(info['sve_bytes'] * 8 == self.pool.target.sve_bits for info in self.pool.workers))
        finally:
            self.assertEqual(libc.prctl(50, original, 0, 0, 0) & 65535, original & 65535)


if __name__ == '__main__': unittest.main()
