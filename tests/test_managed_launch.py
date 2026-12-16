import ctypes
from concurrent.futures import ThreadPoolExecutor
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
from aks.parallel import ParallelExecutable, PreparedLaunch
from aks.pool import NativePool, PoolError, _Result
from aks.runtime import PreparedCall


class ManagedLaunchTests(unittest.TestCase):
    checks, dispatch = 'python', 'ctypes'

    def fixture(self):
        pool = NativePool.__new__(NativePool)
        pool._pid, pool._pointer = os.getpid(), ctypes.c_void_p(1)
        pool._condition, pool._borrowed, pool._closing = threading.Condition(), 0, False
        pool.target = Target('fixture')
        pool.compiler = object()
        state = {'runs': 0, 'status': 0}
        def run(pointer, tasks, count, policy, result):
            state['runs'] += 1
            state['policy'] = policy
            if 'wait' in state: state['wait']()
            ctypes.cast(result, ctypes.POINTER(_Result)).contents.completed = count
            return state['status']
        pool._handle = SimpleNamespace(aks_pool_run=run, aks_pool_destroy=lambda _: 0)
        self.addCleanup(pool.close)
        executable = ParallelExecutable.__new__(ParallelExecutable)
        executable.schedule = Schedule(threads=2)
        executable._check_target = lambda target=None: None
        arrays, outputs, workspace = (np.ones((3, 4), np.float32),), (np.zeros((3, 4), np.float32),), np.empty(12, np.float32)
        prepared = SimpleNamespace(_guard=PreparedCall(executable, arrays, outputs, workspace),
                                   _batch=SimpleNamespace(pool=pool, _tasks=()))
        def make_guard(compiler, buffers):
            signatures = tuple(PreparedCall._signature(a) for a in buffers)
            def check():
                if tuple(PreparedCall._signature(a) for a in buffers) != signatures:
                    raise ValueError('parent metadata changed')
            return check
        def make_dispatch(compiler, owner, tasks, retained):
            def dispatch(policy):
                result = _Result()
                status = run(owner._pointer, tasks, len(tasks), policy, ctypes.byref(result))
                return (status, result.completed, result.failed_task, result.task_status) if status else None
            return tuple(lambda p=p: dispatch(p) for p in range(3))
        with patch.object(ParallelExecutable, 'prepare', return_value=prepared), \
             patch('aks.buffer_guard.prepare_native_guard', side_effect=make_guard), \
             patch('aks.buffer_guard.prepare_native_dispatch', side_effect=make_dispatch):
            launch = executable.prepare_launch(x=arrays[0], buffer_checks=self.checks, dispatch=self.dispatch)
        return pool, state, launch

    def test_public_interface_exposes_no_child_calls(self):
        pool, state, launch = self.fixture()
        for name in ('tasks', 'calls'):
            with self.assertRaises(AttributeError): getattr(launch, name)
            with self.assertRaises(AttributeError): setattr(launch, name, ())
        for name in ('inputs', 'outputs', 'workspace', 'executable', 'buffer_checks', 'dispatch'):
            with self.assertRaises(AttributeError): setattr(launch, name, None)
        self.assertIs(launch(), launch.outputs)
        self.assertEqual((launch.buffer_checks, launch.dispatch), (self.checks, self.dispatch))
        self.assertTrue(state['policy'])
        with self.assertRaises(TypeError): PreparedLaunch(object())

    def test_invalid_modes_before_preparation(self):
        executable = ParallelExecutable.__new__(ParallelExecutable)
        with patch.object(ParallelExecutable, 'prepare', side_effect=AssertionError('prepared')):
            for key in ('buffer_checks', 'dispatch'):
                with self.assertRaisesRegex(ValueError, key):
                    executable.prepare_launch(**{key: 'unchecked'})

    def test_flat_scopes_return_borrow_on_dispatch_exception(self):
        pool, state, launch = self.fixture()
        with patch.object(pool, '_borrow', side_effect=AssertionError('generator scope')), \
             patch.object(launch._guard, '_claim', side_effect=AssertionError('generator scope')):
            launch()
            state['wait'] = lambda: (_ for _ in ()).throw(KeyboardInterrupt())
            with self.assertRaises(KeyboardInterrupt): launch()
            self.assertEqual(pool._borrowed, 0)
            self.assertFalse(launch._guard._lock.locked())
            del state['wait']
            launch()

    def test_all_parent_metadata_is_checked_before_dispatch(self):
        pool, state, launch = self.fixture()
        for array in (*launch.inputs, *launch.outputs, launch.workspace):
            array.flags.writeable = False
            with self.assertRaises(ValueError): launch()
            array.flags.writeable = True
            array.dtype = np.int32
            with self.assertRaises(ValueError): launch()
            array.dtype = np.float32
            old = array.shape
            array.shape = (array.size, 1)
            with self.assertRaises(ValueError): launch()
            array.shape = old
        self.assertEqual(state['runs'], 0)
        launch()
        self.assertEqual(state['runs'], 1)

    def test_claim_errors_target_checks_and_recovery(self):
        pool, state, launch = self.fixture()
        with launch._guard._claim():
            with self.assertRaises(RuntimeError): launch()
            pid = pool._pid
            pool._pid += 1
            try:
                with self.assertRaises(PoolError) as error: launch()
                self.assertEqual(error.exception.status, 7)
            finally: pool._pid = pid
        with patch.object(launch.executable, '_check_target', side_effect=ValueError('target changed')):
            with self.assertRaisesRegex(ValueError, 'target changed'): launch()
        self.assertEqual(state['runs'], 0)
        for status in (3, 4):
            state['status'] = status
            with self.assertRaises(PoolError): launch()
        state['status'] = 0
        launch()
        self.assertEqual(pool._borrowed, 0)

    def test_lifetime_and_closed_pool(self):
        pool, state, launch = self.fixture()
        reference = weakref.ref(launch.inputs[0])
        gc.collect()
        self.assertIsNotNone(reference())
        pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): launch()
        del launch
        gc.collect()
        self.assertIsNone(reference())

    def test_close_waits_for_managed_dispatch(self):
        pool, state, launch = self.fixture()
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()
        state['wait'] = lambda: (entered.set(), release.wait(3))
        worker = threading.Thread(target=launch)
        worker.start()
        self.assertTrue(entered.wait(2))
        closer = threading.Thread(target=lambda: (pool.close(), closed.set()))
        closer.start()
        try: self.assertFalse(closed.wait(.05))
        finally:
            release.set()
            worker.join(3)
            closer.join(3)
        self.assertFalse(worker.is_alive() or closer.is_alive())
        self.assertTrue(closed.is_set())


class ManagedNativeMetadataTests(ManagedLaunchTests):
    checks = 'native'


class ManagedNativeDispatchTests(ManagedLaunchTests):
    dispatch = 'native'


class ManagedNativeBothTests(ManagedLaunchTests):
    checks, dispatch = 'native', 'native'


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native Linux environment')
class NativeManagedLaunchTests(unittest.TestCase):
    checks, dispatch = 'python', 'ctypes'

    def prepare(self, executable, **inputs):
        return executable.prepare_launch(buffer_checks=self.checks, dispatch=self.dispatch, **inputs)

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

    def test_mutable_inplace_strided_inputs_and_shared_workspace(self):
        x = input_tensor('x', (19, 7))
        for backend in ('llvm', 'c'):
            exe = self.compiler.build(Kernel('managed_inplace', x * 2), backend=backend, pool=self.pool,
                schedule=Schedule(threads=2, task_rows=3, matrix_engine='sve', tile=(1, self.pool.target.sve_bits // 16, 1)))
            array = np.ones((19, 7), np.float32)
            launch = self.prepare(exe, x=array, outputs=[array])
            for _ in range(5): launch()
            np.testing.assert_array_equal(array, 32)
            array.fill(3)
            launch()
            np.testing.assert_array_equal(array, 6)
            other = self.prepare(exe, x=array[:, ::-1])
            np.testing.assert_array_equal(other()[0], 12)
            with self.assertRaises(ValueError): self.prepare(exe, x=array, outputs=[array[::-1]])
            with self.assertRaises(ValueError): self.prepare(exe, x=array, workspace=array)
            class ArraySubclass(np.ndarray): pass
            with self.assertRaisesRegex(TypeError, 'plain numpy.ndarray'):
                self.prepare(exe, x=array.view(ArraySubclass))
            array.shape = (133,)
            with self.assertRaises(ValueError): launch()

    def test_empty_plan_and_internal_checks_not_repeated(self):
        for rows in (0, 13):
            x = input_tensor('x', (rows, 7))
            exe = self.compiler.build(Kernel('managed_empty', x + 1), pool=self.pool,
                                      schedule=Schedule(threads=2, task_rows=3))
            values = np.ones((rows, 7), np.float32)
            launch = self.prepare(exe, x=values)
            with patch('aks.pool.validate_batch', side_effect=AssertionError('repeated proof')):
                for task in launch._batch.calls:
                    # Private fixture access verifies the implementation contract;
                    # these objects are not part of the managed public interface.
                    task._validate = lambda *_: self.fail('repeated internal metadata check')
                np.testing.assert_array_equal(launch()[0], values + 1)

                values.fill(2)
                np.testing.assert_array_equal(launch()[0], values + 1)

    def test_concurrent_independent_launches(self):
        x = input_tensor('x', (31, 7))
        exe = self.compiler.build(Kernel('managed_concurrent', x * 3), pool=self.pool,
                                  schedule=Schedule(threads=2, task_rows=3))
        launches = [self.prepare(exe, x=np.full((31, 7), i, np.float32)) for i in range(8)]
        def run(index):
            for _ in range(5): np.testing.assert_array_equal(launches[index]()[0], index * 3)
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(run, range(len(launches))))

    def test_real_parent_metadata_target_and_scope_guards(self):
        x = input_tensor('x', (13, 7))
        exe = self.compiler.build(Kernel('managed_guards', x + 1), pool=self.pool,
                                  schedule=Schedule(threads=2, task_rows=3))
        launch = self.prepare(exe, x=np.ones((13, 7), np.float32))
        for array in (*launch.inputs, *launch.outputs, launch.workspace):
            array.flags.writeable = False
            with self.assertRaises(ValueError): launch()
            array.flags.writeable = True
            if array.size:
                original = array.dtype
                array.dtype = np.int32 if array.itemsize == 4 else np.int8
                with self.assertRaises(ValueError): launch()
                array.dtype = original
        with patch.object(exe.children[0], '_check_target', side_effect=ValueError('changed child target')):
            with self.assertRaisesRegex(ValueError, 'changed child target'): launch()
        with launch._guard._claim():
            with self.assertRaisesRegex(RuntimeError, 'already in use'): launch()
            self.assertEqual(self.pool._borrowed, 0)
        pid = self.pool._pid
        self.pool._pid += 1
        try:
            with self.assertRaises(PoolError) as error: launch()
            self.assertEqual(error.exception.status, 7)
        finally: self.pool._pid = pid
        np.testing.assert_array_equal(launch()[0], 2)
        self.assertFalse(launch._guard._lock.locked())
        self.assertEqual(self.pool._borrowed, 0)


class NativeManagedMetadataTests(NativeManagedLaunchTests):
    checks = 'native'


class NativeManagedDispatchTests(NativeManagedLaunchTests):
    dispatch = 'native'


class NativeManagedBothTests(NativeManagedLaunchTests):
    checks, dispatch = 'native', 'native'


if __name__ == '__main__': unittest.main()
