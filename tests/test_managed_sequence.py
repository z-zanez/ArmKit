import ctypes
import gc
import weakref
import unittest
from unittest.mock import patch

import numpy as np

from aks.pool import PoolError
from aks.runtime import Executable
import test_shared_launch as fixtures


class ManagedSequenceTests(unittest.TestCase):
    def fixture(self, policy='dynamic'):
        fixture = fixtures.SharedLaunchTests()
        self.addCleanup(fixture.doCleanups)
        return fixture.fixture(policy)

    def serial(self, state, shape=(33, 17)):
        from aks import Kernel, input_tensor
        executable = Executable.__new__(Executable)
        executable._resolver = None
        x = input_tensor('x', shape, 'i32')
        executable.kernel, executable.workspace_bytes = Kernel('serial_tail', x + 1), 0
        executable._check_target = lambda current=None: None
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)
        def run(*args):
            state['events'].append(('serial', 0, 0))
            return 0
        executable._call = prototype(run)
        return executable

    def test_order_policies_repeated_launch_and_parent_claims(self):
        for policy, code in (('static', 0), ('dynamic', 1), ('caller', 2)):
            pool, state, executable, launch = self.fixture(policy)
            tail = self.serial(state).prepare(x=launch.outputs[0])
            plan = pool.prepare_sequence((launch, tail, launch))
            self.assertEqual([s.policy for s in plan._native_stages], [code, code, 2, code, code])
            roles = ['prepare'] * len(executable._shared[1]) + ['compute'] * len(executable.children)
            for _ in range(2):
                state['events'].clear()
                with patch.object(pool, '_acquire_borrow', wraps=pool._acquire_borrow) as borrow:
                    result = plan()
                self.assertEqual(borrow.call_count, 1)
                self.assertEqual([r[0] for r in state['events']], roles + ['serial'] + roles)
                self.assertIs(result[0][0], launch.outputs[0])
                self.assertEqual(pool._borrowed, 0)
                self.assertFalse(launch._guard._lock.locked())
            with launch._guard._claim(), self.assertRaisesRegex(RuntimeError, 'already in use'):
                plan()
            self.assertFalse(plan._lock.locked())

    def test_failed_preparation_stops_all_later_calls_and_recovers(self):
        pool, state, _, launch = self.fixture()
        tail = self.serial(state).prepare(x=launch.outputs[0])
        plan = pool.prepare_sequence((launch, tail))
        state['failure'] = 'prepare'
        with self.assertRaises(PoolError): plan()
        self.assertTrue(all(row[0] == 'prepare' for row in state['events']))
        self.assertEqual(pool._borrowed, 0)
        self.assertTrue(all(not lock.locked() for lock in plan._claim_locks))
        state['failure'] = None
        plan()
        self.assertEqual(state['events'][-1][0], 'serial')

    def test_parent_metadata_foreign_pool_and_closed_pool(self):
        pool, state, _, launch = self.fixture()
        other, _, _, _ = self.fixture()
        with self.assertRaisesRegex(ValueError, 'same pool'): other.prepare_sequence((launch,))
        plan = pool.prepare_sequence((launch,))
        launch.inputs[0].shape = (9, 33)
        with self.assertRaisesRegex(ValueError, 'metadata'): plan()
        self.assertEqual(state['events'], [])
        launch.inputs[0].shape = (33, 9)
        pool.close()
        with self.assertRaises(RuntimeError): plan()

    def test_cross_call_scratch_tensor_alias_rejected_and_scratch_reuse_allowed(self):
        pool, _, executable, launch = self.fixture()
        shape = (launch.workspace.nbytes // 4,)
        tail = self.serial(dict(events=[]), shape).prepare(x=launch.workspace.view('i4')[:shape[0]])
        with self.assertRaisesRegex(ValueError, 'workspace'): pool.prepare_sequence((launch, tail))
        second = executable.prepare_launch(a=launch.inputs[0], b=launch.inputs[1], workspace=launch.workspace)
        pool.prepare_sequence((launch, second))()

    def test_target_exception_releases_all_claims(self):
        pool, _, executable, launch = self.fixture()
        plan = pool.prepare_sequence((launch,))
        with patch.object(executable, '_check_target', side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt): plan()
        self.assertEqual(pool._borrowed, 0)
        self.assertTrue(all(not lock.locked() for lock in plan._claim_locks))
        plan()

    def test_sequence_retains_launch_and_rejects_unsupported_calls(self):
        pool, _, _, launch = self.fixture()
        with self.assertRaises(TypeError): pool.prepare_sequence((launch, object()))
        reference = weakref.ref(launch.executable)
        plan = pool.prepare_sequence((launch,))
        del launch
        gc.collect()
        self.assertIsNotNone(reference())
        plan()


if __name__ == '__main__': unittest.main()
