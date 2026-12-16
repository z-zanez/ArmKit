import gc
import os
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import AsyncExecutionError, AsyncRuntime, Kernel, Schedule, input_tensor
from aks.parallel import PreparedLaunch
from aks.pool import NativePool
from aks.runtime import Compiler
import test_async_runtime as async_tests
import test_managed_launch as managed_tests


class AsyncManagedTests(unittest.TestCase):
    checks, dispatch = 'python', 'ctypes'
    setUp = async_tests.AsyncRuntimeTests.setUp
    runtime = async_tests.AsyncRuntimeTests.runtime
    blocker = async_tests.AsyncRuntimeTests.blocker

    def fixture(self):
        pool, state, launch = managed_tests.ManagedLaunchTests.fixture(self)
        pool.cpus = (2, 3)
        launch.executable.pool = pool
        return pool, state, launch

    def test_parent_buffers_drive_copy_and_scratch_dependencies(self):
        runtime = self.runtime()
        pool, state, launch = self.fixture()
        gate, release = self.blocker(runtime)
        source = np.full_like(launch.inputs[0], 7)
        output = np.empty_like(launch.outputs[0])
        ingress = runtime.copy(source, launch.inputs[0], after=(gate,))
        compute = runtime.submit(launch)
        egress = runtime.copy(launch.outputs[0], output)
        scratch = runtime.copy(np.zeros_like(launch.workspace), launch.workspace)
        self.assertIn(ingress.record['index'], compute.record['dependencies'])
        self.assertIn(compute.record['index'], egress.record['dependencies'])
        self.assertIn(compute.record['index'], scratch.record['dependencies'])
        release.set()
        runtime.synchronize(3)
        self.assertEqual(state['runs'], 1)
        np.testing.assert_array_equal(launch.inputs[0], 7)
        np.testing.assert_array_equal(output, 0)
        for name in ('tasks', 'calls'):
            self.assertFalse(hasattr(launch, name))

    def test_managed_entry_preserves_guards_and_failure_drains(self):
        runtime = self.runtime()
        pool, state, launch = self.fixture()
        gate, release = self.blocker(runtime)
        compute = runtime.submit(launch)
        output = np.full_like(launch.outputs[0], -99)
        egress = runtime.copy(launch.outputs[0], output)
        launch.inputs[0].shape = (12,)
        release.set()
        with self.assertRaisesRegex(AsyncExecutionError, 'metadata'): compute.wait(3)
        with self.assertRaises(AsyncExecutionError): egress.wait(3)
        self.assertEqual(state['runs'], 0)
        np.testing.assert_array_equal(output, -99)

    def test_closed_pool_and_target_failure_are_not_bypassed(self):
        for closed in (False, True):
            runtime = self.runtime()
            pool, state, launch = self.fixture()
            if closed: pool.close()
            else: launch.executable._check_target = lambda _: (_ for _ in ()).throw(ValueError('bad target'))
            with self.assertRaises(AsyncExecutionError): runtime.submit(launch).wait(3)
            self.assertEqual(state['runs'], 0)
            self.assertEqual(pool._borrowed, 0)
            self.assertFalse(launch._guard._lock.locked())

    def test_budget_validation_and_caller_cpu_restoration(self):
        runtime = self.runtime()
        pool, state, launch = self.fixture()
        # The executable can be reused/reconfigured; the prepared batch retains
        # its original execution pool, which must determine the CPU contract.
        launch.executable.pool = object()
        for cpus, error in (((2, 9), 'budget'), ((1, 2), 'overlap')):
            pool.cpus = cpus
            with self.assertRaisesRegex(ValueError, error): runtime.submit(launch)
        pool.cpus = (2, 3)
        launch._policy = 'caller'
        seen = []
        with patch.object(PreparedLaunch, '__call__', lambda self: seen.append(os.sched_getaffinity(0))):
            runtime.submit(launch).wait(3)
        runtime.submit(async_tests.prepared_stub((), (), lambda: seen.append(os.sched_getaffinity(0)))).wait(3)
        self.assertEqual(seen, [{2}, {1}])

    def test_queued_launch_retains_then_releases_parents(self):
        runtime = self.runtime()
        pool, state, launch = self.fixture()
        references = [weakref.ref(a) for a in (*launch.inputs, *launch.outputs, launch.workspace)]
        gate, release = self.blocker(runtime)
        event = runtime.submit(launch)
        del launch
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in references))
        release.set()
        event.wait(3)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in references))


class AsyncManagedNativeGuardTests(AsyncManagedTests):
    checks, dispatch = 'native', 'native'


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeAsyncManagedTests(unittest.TestCase):
    def test_managed_copy_compute_writeback_both_backends_all_policies(self):
        cpus = sorted(os.sched_getaffinity(0))[:4]
        self.assertEqual(len(cpus), 4)
        with tempfile.TemporaryDirectory() as directory:
            compiler = Compiler(cache_dir=directory)
            x = input_tensor('x', (19, 7))
            with NativePool(2, cpus=cpus[2:], compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    for policy in ('caller', 'static', 'dynamic'):
                        executable = compiler.build(Kernel('async_managed', x * 2 + 1), backend=backend,
                            pool=pool, schedule=Schedule(threads=2, task_rows=3, task_policy=policy,
                                matrix_engine='sve', tile=(1, pool.target.sve_bits // 16, 1)))
                        for checks, dispatch in (('python', 'ctypes'), ('native', 'native')):
                            with self.subTest(backend=backend, policy=policy, checks=checks):
                                source = np.arange(133, dtype=np.float32).reshape(19, 7)
                                staging, output, destination = [np.empty_like(source) for _ in range(3)]
                                launch = executable.prepare_launch(x=staging, outputs=(output,),
                                    buffer_checks=checks, dispatch=dispatch)
                                runtime = AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1])
                                try:
                                    for repeat in range(3):
                                        source += 1
                                        runtime.copy(source, staging)
                                        runtime.submit(launch)
                                        runtime.copy(output, destination).wait(10)
                                        np.testing.assert_array_equal(destination, source * 2 + 1)
                                    staging.shape = (133,)
                                    with self.assertRaisesRegex(AsyncExecutionError, 'metadata'):
                                        runtime.submit(launch).wait(10)
                                    with self.assertRaises(AsyncExecutionError): runtime.synchronize()
                                finally:
                                    runtime.close()


if __name__ == '__main__': unittest.main()
