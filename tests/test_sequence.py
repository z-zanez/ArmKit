from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import os
import tempfile
import threading
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.pool import NativePool, PoolError, PreparedBatch, _Result
from aks.runtime import PreparedCall


FUNCTION = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)


class SequenceTests(unittest.TestCase):
    def test_fixed_policy_does_not_repeat_general_parsing(self):
        from aks.pool import PreparedSequence
        with patch('aks.pool.policy_code', side_effect=AssertionError('general policy parser')):
            self.assertEqual(PreparedSequence._policy_code('caller'), 2)
            for invalid in ('static', 'dynamic', 'unknown', None):
                with self.assertRaises(ValueError): PreparedSequence._policy_code(invalid)

    def setUp(self):
        pool = NativePool.__new__(NativePool)
        pool._pid, pool._pointer = os.getpid(), ctypes.c_void_p(1)
        pool._condition, pool._borrowed, pool._closing = threading.Condition(), 0, False
        pool.target = object()
        self.executions = []
        def run(pointer, tasks, count, policy, output):
            self.executions.append((ctypes.addressof(tasks), count, policy))
            result = ctypes.cast(output, ctypes.POINTER(_Result)).contents
            result.completed, result.failed_task, result.task_status = 0, (1 << 64) - 1, 0
            for index in range(count):
                task = tasks[index]
                status = FUNCTION(task.function)(task.inputs, task.outputs, task.strides, task.workspace)
                if status:
                    result.failed_task, result.task_status = index, status
                    return 3
                result.completed += 1
            return 0
        pool._handle = SimpleNamespace(aks_pool_run=run, aks_pool_destroy=lambda _: 0)
        self.pool = pool
        self.addCleanup(pool.close)

    @staticmethod
    def call(source, output, operation, workspace=None):
        def execute(*_):
            value = operation(source, output)
            return int(value) if isinstance(value, int) else 0
        executable = SimpleNamespace(_check_target=lambda _: None, _call=FUNCTION(execute))
        return PreparedCall(executable, [source], [output],
                            np.empty(0, np.uint8) if workspace is None else workspace)

    def test_dependencies_order_reuse_and_one_dispatch(self):
        x, y, z = [np.arange(16, dtype=np.float32) for _ in range(3)]
        calls = [self.call(x, y, lambda a, b: np.add(a, 1, out=b)),
                 self.call(y, z, lambda a, b: np.multiply(a, 2, out=b))]
        with self.assertRaises(ValueError): self.pool.prepare(calls)
        sequence = self.pool.prepare_sequence(calls)
        for step in range(3):
            x[:] = step
            self.assertIs(sequence(), sequence.outputs)
            np.testing.assert_array_equal(z, (step + 1) * 2)
        self.assertEqual(len({item[0] for item in self.executions}), 1)
        self.assertEqual([item[1:] for item in self.executions], [(2, 2)] * 3)

    def test_repeated_call_and_final_buffer_not_snapshot(self):
        values = np.zeros(8, np.float32)
        call = self.call(values, values, lambda a, b: np.add(a, 1, out=b))
        sequence = self.pool.prepare_sequence([call] * 3)
        self.assertEqual(len(sequence._claim_locks), 2)
        results = sequence()
        self.assertTrue(all(result[0] is values for result in results))
        np.testing.assert_array_equal(values, 3)
        sequence()
        np.testing.assert_array_equal(values, 6)

    def test_workspace_reuse_and_tensor_overlap(self):
        x, y, z = [np.ones(16, np.float32) for _ in range(3)]
        scratch = np.empty(64, np.uint8)
        first = self.call(x, y, lambda a, b: np.copyto(b, a), scratch)
        second = self.call(y, z, lambda a, b: np.copyto(b, a), scratch)
        self.pool.prepare_sequence([first, second])()
        bad = self.call(x, y, lambda *_: None, z.view(np.uint8))
        with self.assertRaisesRegex(ValueError, 'workspace'): self.pool.prepare_sequence([bad, second])

    def test_failures_stop_and_release_claims(self):
        x, y, z = [np.zeros(4, np.float32) for _ in range(3)]
        fail = {'enabled': True}
        calls = [self.call(x, y, lambda a, b: np.add(a, 2, out=b)),
                 self.call(y, z, lambda *_: 19 if fail['enabled'] else 0),
                 self.call(y, z, lambda a, b: np.add(a, 3, out=b))]
        sequence = self.pool.prepare_sequence(calls)
        with self.assertRaises(PoolError) as error: sequence()
        self.assertEqual((error.exception.completed, error.exception.failed_task, error.exception.task_status), (1, 1, 19))
        np.testing.assert_array_equal(y, 2)
        np.testing.assert_array_equal(z, 0)
        fail['enabled'] = False
        sequence()
        np.testing.assert_array_equal(z, 5)

    def test_metadata_and_policy_rejected_before_dispatch(self):
        x, y = np.ones(8, np.float32), np.zeros(8, np.float32)
        call = self.call(x, y, lambda a, b: np.copyto(b, a))
        sequence = self.pool.prepare_sequence([call])
        with self.assertRaises(TypeError): sequence(policy='dynamic')
        with self.assertRaisesRegex(ValueError, 'caller'): PreparedBatch.__call__(sequence, policy='dynamic')
        with self.assertRaises(TypeError): self.pool.prepare_sequence([object()])
        x.shape = (2, 4)
        with self.assertRaisesRegex(ValueError, 'metadata changed'): sequence()
        x.shape = (8,)
        self.assertEqual(self.executions, [])
        sequence()

    def test_claims_fork_empty_and_closed_pool(self):
        x = np.ones(8, np.float32)
        call = self.call(x, x, lambda a, b: np.add(a, 1, out=b))
        sequence = self.pool.prepare_sequence([call, call])
        with call._claim():
            with self.assertRaises(RuntimeError): sequence()
        with sequence._claim():
            with self.assertRaises(RuntimeError): sequence()
            self.pool._pid += 1
            try:
                with self.assertRaises(PoolError): sequence()
            finally: self.pool._pid = os.getpid()
        self.assertEqual(self.pool.prepare_sequence([])(), ())
        self.pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): sequence()

    def test_overlapping_plans_reject_then_recover(self):
        x = np.ones(8, np.float32)
        first = self.call(x, x, lambda a, b: np.add(a, 1, out=b))
        second = self.call(x, x, lambda a, b: np.add(a, 2, out=b))
        left = self.pool.prepare_sequence([first, second])
        right = self.pool.prepare_sequence([second, first])
        with left._claim_all():
            with self.assertRaises(RuntimeError): right()
            self.assertFalse(right._lock.locked())
            self.assertTrue(first._lock.locked() and second._lock.locked())
        right()
        np.testing.assert_array_equal(x, 4)

    def test_lifetimes_and_properties(self):
        x, y = np.ones(8, np.float32), np.zeros(8, np.float32)
        reference = weakref.ref(x)
        sequence = self.pool.prepare_sequence([self.call(x, y, lambda a, b: np.copyto(b, a))])
        del x
        gc.collect()
        self.assertIsNotNone(reference())
        for name in ('calls', 'outputs', 'pool'):
            with self.assertRaises(AttributeError): setattr(sequence, name, None)
        del sequence
        gc.collect()
        self.assertIsNone(reference())

    def test_close_waits_for_complete_sequence(self):
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()
        x = np.ones(8, np.float32)
        def hold(*_):
            entered.set()
            release.wait(3)
        sequence = self.pool.prepare_sequence([self.call(x, x, hold)])
        worker = threading.Thread(target=sequence)
        worker.start()
        self.assertTrue(entered.wait(2))
        closer = threading.Thread(target=lambda: (self.pool.close(), closed.set()))
        closer.start()
        try: self.assertFalse(closed.wait(.05))
        finally:
            release.set()
            worker.join(3)
            closer.join(3)
        self.assertFalse(worker.is_alive() or closer.is_alive())
        self.assertTrue(closed.is_set())


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeSequenceTests(unittest.TestCase):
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

    def test_dependency_mutation_and_repeated_inplace(self):
        x = input_tensor('x', (17,))
        for backend in ('llvm', 'c'):
            add = self.compiler.build(Kernel('sequence_add', x + 1), backend=backend)
            multiply = self.compiler.build(Kernel('sequence_mul', x * 3), backend=backend)
            data = np.arange(17, dtype=np.float32)[::-1]
            first = add.prepare(x=data)
            second = multiply.prepare(x=first.outputs[0])
            inplace = add.prepare(x=second.outputs[0], outputs=second.outputs)
            sequence = self.pool.prepare_sequence([first, second, inplace, inplace])
            for step in range(3):
                data[:] = np.arange(17) + step
                sequence()
                np.testing.assert_array_equal(second.outputs[0], (data + 1) * 3 + 2)

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires SVE/SME')
    def test_mixed_engines_shared_scratch_and_vector_state(self):
        libc = ctypes.CDLL(None)
        libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
        libc.prctl.restype = ctypes.c_int
        original = [libc.prctl(get, 0, 0, 0, 0) for get in (51, 64)]
        for backend in ('llvm', 'c'):
            a, b = input_tensor('a', (17, 13)), input_tensor('b', (13, 19))
            x = input_tensor('x', (17, 19))
            product = self.compiler.build(Kernel('sequence_mm', a @ b), backend=backend,
                schedule=Schedule(matrix_engine='sme', tile=(16, 32, 32)))
            norm = self.compiler.build(Kernel('sequence_norm', x / (x.abs().max(1, keepdims=True) + 1)),
                backend=backend, schedule=Schedule(matrix_engine='sve', tile=(1, self.pool.target.sve_bits // 16, 1)))
            rng = np.random.default_rng(91)
            av, bv = rng.normal(size=(17, 13)).astype(np.float32), rng.normal(size=(13, 19)).astype(np.float32)
            scratch = np.empty(max(product.workspace_bytes, norm.workspace_bytes), np.uint8)
            first = product.prepare(a=av, b=bv, workspace=scratch)
            second = norm.prepare(x=first.outputs[0], workspace=scratch)
            sequence = self.pool.prepare_sequence([first, second])
            affinity = os.sched_getaffinity(0)
            changed = []
            try:
                for value, set_op in zip(original, (50, 63)):
                    length = 16 if value & 65535 != 16 else 32
                    changed.append(libc.prctl(set_op, length | (1 << 17), 0, 0, 0))
                    self.assertEqual(changed[-1] & 65535, length)
                sequence()
                self.assertEqual([libc.prctl(get, 0, 0, 0, 0) for get in (51, 64)], changed)
                self.assertEqual(os.sched_getaffinity(0), affinity)
            finally:
                for value, set_op in zip(original, (50, 63)):
                    self.assertEqual(libc.prctl(set_op, value, 0, 0, 0), value)
            expected = av.astype(np.float64) @ bv.astype(np.float64)
            expected /= np.max(np.abs(expected), axis=1, keepdims=True) + 1
            np.testing.assert_allclose(second.outputs[0], expected, rtol=2e-5, atol=2e-6)

    def test_distinct_concurrent_sequences(self):
        x = input_tensor('x', (13,))
        executable = self.compiler.build(Kernel('sequence_concurrent', x + 1))
        sequences = []
        for index in range(8):
            data = np.full(13, index, np.float32)
            first = executable.prepare(x=data)
            second = executable.prepare(x=first.outputs[0])
            sequences.append(self.pool.prepare_sequence([first, second]))
        def run(index):
            for _ in range(4):
                result = sequences[index]()[-1][0]
                np.testing.assert_array_equal(result, index + 2)
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(run, range(8)))


if __name__ == '__main__': unittest.main()
