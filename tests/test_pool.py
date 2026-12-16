from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
import weakref

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.pool import NativePool, PoolError, policy_code, validate_batch, validate_cpus
from aks.runtime import PreparedCall


class PoolContractTests(unittest.TestCase):
    def test_policy_codes(self):
        self.assertEqual([policy_code(p) for p in ('static', 'dynamic', 'caller')], [0, 1, 2])
        for invalid in ('random', '', None, 2):
            with self.assertRaises(ValueError): policy_code(invalid)

    @staticmethod
    def call(inputs, outputs, workspace=None):
        executable = SimpleNamespace(_check_target=lambda target: None)
        return PreparedCall(executable, inputs, outputs,
                            np.empty(0, np.float32) if workspace is None else workspace)

    def test_worker_budget_and_affinity(self):
        self.assertEqual(validate_cpus(2, None, {3, 5, 8}), (3, 5))
        self.assertEqual(validate_cpus(2, [8, 3], {3, 5, 8}), (8, 3))
        for workers, cpus in [(0, None), (True, None), (4, None), (2, [3, 3]),
                              (2, [3, 4]), (2, [3]), (1, [True])]:
            with self.assertRaises(ValueError): validate_cpus(workers, cpus, {3, 5, 8})

    def test_independent_reads_and_disjoint_slices(self):
        x, out = np.arange(16, dtype=np.float32), np.empty(32, np.float32)
        calls = [self.call([x], [out[:16]]), self.call([x[::-1]], [out[16:]])]
        validate_batch(calls)
        validate_batch([])
        inplace = [self.call([out[:16]], [out[:16]]), self.call([out[16:]], [out[16:]])]
        validate_batch(inplace)

    def test_interleaved_and_reversed_output_views(self):
        x = np.arange(65, dtype=np.float64)
        out = np.empty_like(x)
        first = self.call([x], [out[::-2]])
        validate_batch([first, self.call([x[::-1]], [out[1::2]])])
        with self.assertRaises(ValueError):
            validate_batch([first, self.call([x], [out[2:3]])])

    def test_dependency_and_workspace_overlap_rejected(self):
        x, y, z = [np.empty(16, np.float32) for _ in range(3)]
        first, second = self.call([x], [y]), self.call([y], [z])
        for calls in ([first, second], [second, first], [first, first]):
            with self.assertRaises(ValueError): validate_batch(calls)
        with self.assertRaises(ValueError):
            validate_batch([self.call([x], [y]), self.call([x], [y])])
        scratch = np.empty(32, np.float32)
        with self.assertRaises(ValueError):
            validate_batch([self.call([x], [y], scratch[:20]), self.call([x], [z], scratch[12:])])
        with self.assertRaises(TypeError): validate_batch([object()])

    def test_metadata_change_and_reentry_rejected(self):
        x, y = np.arange(16, dtype=np.float32), np.empty(16, np.float32)
        call = self.call([x], [y])
        call._validate()
        with self.assertRaises(AttributeError): call.workspace = np.empty(1, np.float32)
        with call._claim():
            with self.assertRaises(RuntimeError):
                with call._claim(): pass
        y.flags.writeable = False
        with self.assertRaises(ValueError): call._validate()
        y.flags.writeable = True
        x.shape = (4, 4)
        with self.assertRaises(ValueError): call._validate()

    def test_preparation_retains_storage(self):
        x = np.ones(16, np.float32)
        reference = weakref.ref(x)
        call = self.call([x], [np.empty_like(x)])
        del x
        gc.collect()
        self.assertIsNotNone(reference())
        self.assertEqual(call._inputs[0], call.inputs[0].ctypes.data)
        del call
        gc.collect()
        self.assertIsNone(reference())

    def test_error_details(self):
        error = PoolError(3, SimpleNamespace(completed=7, failed_task=2, task_status=-9))
        self.assertEqual((error.completed, error.failed_task, error.task_status), (7, 2, -9))

    def test_close_waits_for_borrowed_calls(self):
        pool = NativePool.__new__(NativePool)
        pool._pid, pool._pointer = os.getpid(), ctypes.c_void_p(1)
        pool._condition, pool._borrowed, pool._closing = threading.Condition(), 0, False
        destroyed = []
        pool._handle = SimpleNamespace(aks_pool_destroy=lambda _: destroyed.append(1) or 0)
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()
        def active():
            with pool._borrow():
                entered.set()
                release.wait(3)
        def close():
            pool.close()
            closed.set()
        worker = threading.Thread(target=active)
        worker.start()
        self.assertTrue(entered.wait(2))
        closer = threading.Thread(target=close)
        closer.start()
        try:
            self.assertFalse(closed.wait(.05))
            self.assertEqual(destroyed, [])
        finally:
            release.set()
            worker.join(3)
            closer.join(3)
        self.assertFalse(worker.is_alive() or closer.is_alive())
        self.assertEqual(destroyed, [1])
        pool.close()
        self.assertEqual(destroyed, [1])
        with self.assertRaises(RuntimeError):
            with pool._borrow(): pass

    def test_fork_guard_precedes_lock_access(self):
        pool = NativePool.__new__(NativePool)
        pool._pid = os.getpid() + 1
        with self.assertRaises(PoolError) as caught:
            with pool._borrow(): pass
        self.assertEqual(caught.exception.status, 7)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires allocated native compiler environment')
class NativePoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        retained = os.environ.get('AKS_TEST_ARTIFACTS')
        cls.temp = None if retained else tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=retained or cls.temp.name)
        cls.workers = min(4, len(os.sched_getaffinity(0)))

    @classmethod
    def tearDownClass(cls):
        if cls.temp: cls.temp.cleanup()

    def test_scalar_reuse_and_static_dynamic(self):
        x = input_tensor('x', (127,))
        shared = np.arange(127, dtype=np.float32)[::-1]
        for backend in ('llvm', 'c'):
            executable = self.compiler.build(Kernel('pool_scalar', x * 3 + 2), backend=backend)
            with NativePool(self.workers, compiler=self.compiler) as pool:
                identities = pool.workers
                self.assertEqual(tuple(w['cpu'] for w in identities), pool.cpus)
                calls = [executable.prepare(x=shared) for _ in range(19)]
                for policy in ('static', 'dynamic', 'caller'):
                    for step in range(4):
                        shared[:] = np.arange(127) + step
                        for outputs in pool.run(calls, policy=policy):
                            np.testing.assert_array_equal(outputs[0], shared * 3 + 2)
                    self.assertEqual(tuple(w['cpu'] for w in pool.workers), pool.cpus)
                    self.assertTrue(all(w['tid'] > 0 for w in pool.workers))
                self.assertEqual(pool.run([]), ())
                self.assertFalse(pool.cancel())
            with self.assertRaises(RuntimeError): pool.run(calls)
            pool.close()

    def test_multihost_submission_and_prepared_direct(self):
        x = input_tensor('x', (63,))
        executable = self.compiler.build(Kernel('pool_host', x + 1))
        with NativePool(self.workers, compiler=self.compiler) as pool:
            def submit(index):
                data = np.full(63, index, np.float32)
                calls = [executable.prepare(x=data) for _ in range(5)]
                for outputs in pool.run(calls): np.testing.assert_array_equal(outputs[0], data + 1)
                np.testing.assert_array_equal(calls[0]()[0], data + 1)
            with ThreadPoolExecutor(max_workers=4) as host:
                list(host.map(submit, range(16)))

    def test_overlap_and_changed_metadata_before_execution(self):
        x = input_tensor('x', (16,))
        executable = self.compiler.build(Kernel('pool_alias', x + 1))
        data = np.zeros(32, np.float32)
        calls = [executable.prepare(x=data[:16], outputs=(data[:16],)),
                 executable.prepare(x=data[16:], outputs=(data[16:],))]
        with NativePool(self.workers, compiler=self.compiler) as pool:
            pool.run(calls)
            np.testing.assert_array_equal(data, np.ones(32))
            with self.assertRaises(ValueError): pool.run([calls[0], calls[0]])
            dependent = executable.prepare(x=data[:16])
            with self.assertRaises(ValueError): pool.run([calls[0], dependent])
            data_view = calls[0].inputs[0]
            data_view.shape = (4, 4)
            with self.assertRaises(ValueError): pool.run([calls[0]])

    def test_native_lifecycle_concurrency_cancel_and_failure_probe(self):
        with NativePool(self.workers, compiler=self.compiler) as pool:
            import aks.pool as module
            source = Path(__file__).with_name('pool_probe.cpp')
            binary = self.compiler.cache / 'pool-probe'
            native = Path(module.__file__).parent / 'native'
            command = [self.compiler.identity['compiler'], *self.compiler.toolchain.flags,
                       '-std=c++17', '-pthread', '-I' + str(native), str(source), str(pool.library),
                       '-lstdc++', '-Wl,-rpath,' + str(pool.library.parent), '-o', str(binary)]
            gcc = os.environ.get('AKS_GCC_ROOT')
            if gcc: command.append('-Wl,-rpath,' + str(Path(gcc) / 'lib64'))
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
            result = subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=45)
            print(result.stdout, end='')
            self.assertIn('POOL_PROBE_PASS', result.stdout)

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated SME/SVE machine')
    def test_arm_backends_and_worker_vector_lengths(self):
        target = Target.host()
        x = input_tensor('x', (65,))
        a, b = input_tensor('a', (17, 13)), input_tensor('b', (13, 19))
        ai, bi = input_tensor('ai', (17, 13), 'i8'), input_tensor('bi', (13, 19), 'i8')
        values = {'a': np.arange(221, dtype=np.float32).reshape(17, 13) / 64,
                  'b': np.arange(247, dtype=np.float32).reshape(13, 19) / 64}
        integers = {'ai': (np.arange(221).reshape(17, 13) % 11 - 5).astype(np.int8),
                    'bi': (np.arange(247).reshape(13, 19) % 13 - 6).astype(np.int8)}
        with NativePool(self.workers, compiler=self.compiler) as pool:
            for info in pool.workers:
                self.assertEqual(info['sve_bytes'] * 8, target.sve_bits)
                self.assertEqual(info['sme_bytes'] * 8, target.sme_bits)
            for backend in ('llvm', 'c'):
                vector = self.compiler.build(Kernel('pool_sve', x * 2 + 1), backend=backend,
                    schedule=Schedule(matrix_engine='sve', tile=(1, 64, 1), vector_loop='split-full'))
                matrix = self.compiler.build(Kernel('pool_sme', a @ b + 1), backend=backend,
                    schedule=Schedule(matrix_engine='sme', tile=(16, 32, 32)))
                integer_matrix = self.compiler.build(Kernel('pool_smopa', ai @ bi), backend=backend,
                    schedule=Schedule(matrix_engine='sme', tile=(16, 32, 32)))
                calls = []
                for _ in range(7):
                    calls += [vector.prepare(x=np.arange(65, dtype=np.float32)[::-1]),
                              matrix.prepare(**values), integer_matrix.prepare(**integers)]
                batch = pool.prepare(calls)
                for policy in ('static', 'dynamic', 'caller'):
                    outputs = pool.run(calls, policy=policy)
                    for result in outputs[0::3]: np.testing.assert_array_equal(result[0], np.arange(65)[::-1] * 2 + 1)
                    for result in outputs[1::3]: np.testing.assert_allclose(result[0], values['a'] @ values['b'] + 1, rtol=1e-5)
                    for result in outputs[2::3]:
                        np.testing.assert_array_equal(result[0], integers['ai'].astype(np.int32) @ integers['bi'].astype(np.int32))
                    cached = batch(policy=policy)
                    for result in cached[0::3]: np.testing.assert_array_equal(result[0], np.arange(65)[::-1] * 2 + 1)
                    for result in cached[1::3]: np.testing.assert_allclose(result[0], values['a'] @ values['b'] + 1, rtol=1e-5)
                    for result in cached[2::3]:
                        np.testing.assert_array_equal(result[0], integers['ai'].astype(np.int32) @ integers['bi'].astype(np.int32))


if __name__ == '__main__': unittest.main()
