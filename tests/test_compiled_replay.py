import gc
from unittest.mock import patch
import weakref

import numpy as np

import test_native_dispatch as probes


class CompiledReplayTests(probes.NativeDispatchTests):
    """Repeat the dispatch contracts, then exercise the compiled scope itself."""

    def setUp(self):
        from aks.buffer_guard import prepare_native_replay
        from aks.pool import PreparedBatch
        original = PreparedBatch._prepare_dispatch
        def experimental(plan, descriptors, *, staged=False):
            original(plan, descriptors, staged=staged)
            plan._native_replay = prepare_native_replay(plan.pool.compiler)
        override = patch.object(PreparedBatch, '_prepare_dispatch', experimental)
        override.start()
        self.addCleanup(override.stop)

    def make_plan(self, count=2):
        executable = self.executables['llvm']
        calls = [executable.prepare(x=np.ones(17, np.float32)) for _ in range(count)]
        plan = self.pool.prepare_sequence(calls, buffer_checks='native', dispatch='native')
        self.assertIsNotNone(plan._native_replay)
        return plan

    def assert_released(self, plan):
        self.assertEqual(self.pool._borrowed, 0)
        self.assertTrue(all(not lock.locked() for lock in plan._claim_locks))

    def test_current_scope_methods_and_locked_dispatch(self):
        plan = self.make_plan()
        def dispatch():
            self.assertEqual(self.pool._borrowed, 1)
            self.assertTrue(all(lock.locked() for lock in plan._claim_locks))
        with patch.object(self.pool, '_acquire_borrow', wraps=self.pool._acquire_borrow) as acquire, \
             patch.object(self.pool, '_release_borrow', wraps=self.pool._release_borrow) as release, \
             patch.object(plan, '_validate_metadata', wraps=plan._validate_metadata) as metadata, \
             patch.object(plan._executables[0], '_check_target', wraps=plan._executables[0]._check_target) as target, \
             patch.object(plan, '_native_dispatch', (dispatch,) * 3):
            plan()
            acquire.assert_called_once_with()
            release.assert_called_once_with()
            metadata.assert_called_once_with()
            target.assert_called_once_with(self.pool.target)
        self.assert_released(plan)

    def test_partial_claim_failure_releases_only_acquired_locks(self):
        plan = self.make_plan()
        for call in plan.calls: call.outputs[0].fill(-20)
        with plan.calls[1]._claim():
            with self.assertRaisesRegex(RuntimeError, 'already in use'): plan()
            self.assertFalse(plan._lock.locked())
            self.assertFalse(plan.calls[0]._lock.locked())
            self.assertTrue(plan.calls[1]._lock.locked())
            self.assertEqual(self.pool._borrowed, 0)
            for call in plan.calls: np.testing.assert_array_equal(call.outputs[0], -20)
        plan()
        self.assert_released(plan)

    def test_dynamic_exceptions_and_recovery(self):
        plan = self.make_plan()
        for error in (ValueError('target fault'), KeyboardInterrupt('interrupt')):
            with patch.object(plan._executables[0], '_check_target', side_effect=error):
                with self.assertRaises(type(error)): plan()
            self.assert_released(plan)
        with patch.object(plan, '_validate_metadata', side_effect=RuntimeError('metadata fault')):
            with self.assertRaisesRegex(RuntimeError, 'metadata fault'): plan()
        self.assert_released(plan)
        def fail(): raise MemoryError('dispatch fault')
        with patch.object(plan, '_native_dispatch', (fail,) * 3):
            with self.assertRaisesRegex(MemoryError, 'dispatch fault'): plan()
        self.assert_released(plan)
        plan()
        for call in plan.calls: np.testing.assert_array_equal(call.outputs[0], 2)

    def test_invalid_private_state_returns_borrow(self):
        plan = self.make_plan()
        for name, value in (('_claim_locks', []), ('_executables', []), ('_native_dispatch', ())):
            with patch.object(plan, name, value):
                with self.assertRaises(TypeError): plan()
            self.assert_released(plan)
        for policy in (-1, 3):
            with self.assertRaises(ValueError): plan._native_replay(plan, policy)
        with self.assertRaises(TypeError): plan._native_replay(plan)
        self.assert_released(plan)
        plan()

    def test_scope_helper_does_not_retain_plan_or_buffers(self):
        plan = self.make_plan()
        helper = plan._native_replay
        refs = [weakref.ref(item) for item in (plan, *plan.calls, *plan._buffers, plan._tasks)]
        plan()
        del plan
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertTrue(callable(helper))

    def test_mutated_target_requirements_are_not_cached(self):
        plan = self.make_plan()
        metadata = plan._executables[0].metadata['metadata']
        with patch.dict(metadata, target={'features': ['nonexistent-capability']}):
            with self.assertRaisesRegex(ValueError, 'nonexistent-capability'): plan()
        self.assert_released(plan)
        plan()

    def test_cleanup_errors_do_not_skip_other_releases(self):
        plan = self.make_plan()
        original_locks = plan._claim_locks
        class ReleaseFault:
            def acquire(self, blocking): return original_locks[1].acquire(blocking)
            def release(self):
                original_locks[1].release()
                raise RuntimeError('release fault')
        wrapped = (original_locks[0], ReleaseFault(), *original_locks[2:])
        with patch.object(plan, '_claim_locks', wrapped):
            with self.assertRaisesRegex(RuntimeError, 'release fault'): plan()
            with patch.object(plan, '_validate_metadata', side_effect=ValueError('primary fault')):
                with self.assertRaisesRegex(ValueError, 'primary fault'): plan()
        self.assert_released(plan)
        plan()

    def test_borrow_rejection_does_not_touch_claims(self):
        plan = self.make_plan()
        with patch.object(self.pool, '_acquire_borrow', side_effect=RuntimeError('borrow fault')), \
             patch.object(self.pool, '_release_borrow', side_effect=AssertionError('unexpected return')):
            with self.assertRaisesRegex(RuntimeError, 'borrow fault'): plan()
        self.assert_released(plan)

    def test_return_error_releases_claims_and_preserves_primary_error(self):
        plan = self.make_plan()
        release = self.pool._release_borrow
        def failed_return():
            release()
            raise RuntimeError('return fault')
        with patch.object(self.pool, '_release_borrow', side_effect=failed_return):
            with self.assertRaisesRegex(RuntimeError, 'return fault'): plan()
            with patch.object(plan, '_validate_metadata', side_effect=ValueError('primary fault')):
                with self.assertRaisesRegex(ValueError, 'primary fault'): plan()
        self.assert_released(plan)
        plan()
