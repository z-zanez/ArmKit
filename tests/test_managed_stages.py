"""Managed branch composition; portable descriptor and scheduled execution tests."""
import ctypes
import gc
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from aks.pool import PoolError, _Result
from aks.runtime import PreparedCall
import test_managed_sequence as fixtures


class ManagedStageTests(unittest.TestCase):
    def fixture(self, policy='caller'):
        fixture = fixtures.ManagedSequenceTests()
        self.addCleanup(fixture.doCleanups)
        pool, state, executable, left = fixture.fixture(policy)
        right = executable.prepare_launch(a=left.inputs[0], b=left.inputs[1])
        tail = fixture.serial(state).prepare(x=left.outputs[0])
        return pool, state, executable, left, right, tail

    def test_parallel_waves_and_join_keep_one_borrow(self):
        for policy, code in (('static', 0), ('dynamic', 1)):
            pool, state, exe, left, right, tail = self.fixture()
            plan = pool.prepare_stages(((left, right), (), (tail,)),
                                       policies=(policy, 'caller', 'dynamic'))
            producers, consumers = len(exe._shared[1]), len(exe.children)
            self.assertEqual([(s.count, s.policy) for s in plan._native_stages],
                             [(2*producers, code), (2*consumers, code), (0, 2), (1, 1)])
            for _ in range(2):
                state['events'].clear()
                with patch.object(pool, '_acquire_borrow', wraps=pool._acquire_borrow) as borrow:
                    self.assertIs(plan(), plan.outputs)
                self.assertEqual(borrow.call_count, 1)
                self.assertEqual([v[0] for v in state['events']],
                    ['prepare']*(2*producers) + ['compute']*(2*consumers) + ['serial'])
                self.assertEqual(pool._borrowed, 0)
                self.assertTrue(all(not lock.locked() for lock in plan._claim_locks))
            self.assertEqual(plan.calls, (left, right, tail))
            self.assertEqual(plan.stages, ((left, right), (), (tail,)))

    def test_caller_preserves_branch_policies_and_repeated_calls(self):
        pool, state, exe, left, _, tail = self.fixture('static')
        plan = pool.prepare_stages(((left, tail, left),), policies=('caller',))
        self.assertEqual([s.policy for s in plan._native_stages], [0, 0, 2, 0, 0])
        plan()
        roles = ['prepare']*len(exe._shared[1]) + ['compute']*len(exe.children)
        self.assertEqual([v[0] for v in state['events']], roles + ['serial'] + roles)
        self.assertEqual(len(plan._unique_calls), 2)

    def test_unequal_branch_depth_and_serial_task(self):
        pool, state, exe, left, _, tail = self.fixture()
        independent = fixtures.ManagedSequenceTests().serial(state).prepare(x=np.zeros((33, 17), 'i4'))
        plan = pool.prepare_stages(((left, independent), (tail,)))
        self.assertEqual([s.count for s in plan._native_stages],
                         [len(exe._shared[1])+1, len(exe.children), 1])
        plan()
        roles = [v[0] for v in state['events']]
        self.assertEqual(roles.index('serial'), len(exe._shared[1]))
        self.assertEqual(roles[-1], 'serial')

    def test_parent_aliases_duplicate_branches_and_scratch_reuse(self):
        pool, _, exe, left, _, tail = self.fixture()
        for branches in ((left, left), (left, tail)):
            with self.assertRaises(ValueError): pool.prepare_stages((branches,))
        shared = exe.prepare_launch(a=left.inputs[0], b=left.inputs[1], workspace=left.workspace)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            pool.prepare_stages(((left, shared),))
        pool.prepare_stages(((left,), (shared,)))()
        pool.prepare_stages(((left, shared),), policies=('caller',))()
        writer = exe.prepare_launch(a=left.inputs[0], b=left.inputs[1], outputs=left.outputs)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            pool.prepare_stages(((left, writer),))
        size = left.workspace.nbytes // 4
        bad = fixtures.ManagedSequenceTests().serial(dict(events=[]), (size,)).prepare(x=left.workspace.view('i4')[:size])
        with self.assertRaisesRegex(ValueError, 'workspace'):
            pool.prepare_stages(((left,), (bad,)))

    def test_metadata_claims_foreign_pool_and_lifetime(self):
        pool, state, exe, left, right, tail = self.fixture()
        other, _, _, _, _, _ = self.fixture()
        with self.assertRaisesRegex(ValueError, 'same pool'): other.prepare_stages(((left,),))
        with self.assertRaises(TypeError): pool.prepare_stages(((left, object()),))
        plan = pool.prepare_stages(((left, right), (tail,)))
        with right._guard._claim(), self.assertRaisesRegex(RuntimeError, 'already in use'): plan()
        left.inputs[0].shape = (9, 33)
        with self.assertRaisesRegex(ValueError, 'metadata'): plan()
        left.inputs[0].shape = (33, 9)
        self.assertEqual(state['events'], [])
        reference = weakref.ref(exe)
        del exe, left, right, tail
        gc.collect()
        self.assertIsNotNone(reference())
        plan()
        pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): plan()

    def test_failed_preparation_blocks_consumers_join_and_recovers(self):
        pool, state, _, left, right, tail = self.fixture()
        plan = pool.prepare_stages(((left, right), (tail,)))
        state['failure'] = 'prepare'
        with self.assertRaises(PoolError): plan()
        self.assertTrue(all(v[0] == 'prepare' for v in state['events']))
        self.assertEqual(pool._borrowed, 0)
        self.assertTrue(all(not lock.locked() for lock in plan._claim_locks))
        state['failure'] = None
        plan()
        self.assertEqual(state['events'][-1][0], 'serial')

    def test_native_dispatch_and_guard_use_full_plan(self):
        pool, state, _, left, right, tail = self.fixture()
        invocations = []
        def guard(compiler, arrays):
            saved = tuple(PreparedCall._signature(a) for a in arrays)
            def validate():
                if saved != tuple(PreparedCall._signature(a) for a in arrays):
                    raise ValueError('metadata changed')
            return validate
        def dispatch(compiler, owner, descriptors, retained, *, staged):
            self.assertTrue(staged)
            self.assertEqual(retained[1:], (left, right, tail))
            self.assertEqual(len(descriptors), 3)
            def invoke():
                invocations.append(1)
                self.assertTrue(left._guard._lock.locked() and right._guard._lock.locked())
                result = _Result()
                status = owner._handle.aks_pool_run_stages(owner._pointer, descriptors, len(descriptors), ctypes.byref(result))
                return (status, result.completed, result.failed_task, result.task_status) if status else None
            return (invoke,)*3
        with patch('aks.buffer_guard.prepare_native_guard', side_effect=guard), \
             patch('aks.buffer_guard.prepare_native_dispatch', side_effect=dispatch):
            plan = pool.prepare_stages(((left, right), (tail,)), buffer_checks='native', dispatch='native')
        plan()
        state['failure'] = 'prepare'
        with self.assertRaises(PoolError): plan()
        self.assertEqual(len(invocations), 2)
        left.inputs[0].shape = (9, 33)
        with self.assertRaisesRegex(ValueError, 'metadata'): plan()
        self.assertEqual(len(invocations), 2)


if __name__ == '__main__': unittest.main()
