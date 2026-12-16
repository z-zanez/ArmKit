import ctypes
import gc
import os
import tempfile
import threading
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import AsyncExecutionError, AsyncRuntime, Kernel, NumaAllocator, NumaBufferPool, PreparedTransfer, Schedule, input_tensor
from aks.async_runtime import TransferRun, _Operation
from aks.memory import MemoryTopology
from aks.pool import NativePool
from aks.runtime import Compiler, Executable
import test_async_runtime as async_tests
import test_memory as memory_tests


class TransferTests(unittest.TestCase):
    runtime = async_tests.AsyncRuntimeTests.runtime
    blocker = async_tests.AsyncRuntimeTests.blocker

    def setUp(self):
        memory_tests.AllocatorTests.setUp(self)
        async_tests.AsyncRuntimeTests.setUp(self)
        self.pool = NumaBufferPool(NumaAllocator(7, budget_bytes=65536))
        self.addCleanup(self.pool.close)

    def executable(self, size=8, outputs=1):
        x = input_tensor('x', (size,))
        executable = Executable.__new__(Executable)
        executable._resolver = None
        executable.kernel = Kernel('transfer_stub', tuple(x * (i + 2) for i in range(outputs)))
        executable.workspace_bytes = 0
        executable._check_target = lambda target=None: None
        def call(inputs, out, strides, workspace):
            if size:
                source = np.ctypeslib.as_array(ctypes.cast(inputs[0], ctypes.POINTER(ctypes.c_float)), shape=(size,))
                for i in range(outputs):
                    destination = np.ctypeslib.as_array(ctypes.cast(out[i], ctypes.POINTER(ctypes.c_float)), shape=(size,))
                    np.multiply(source, i + 2, out=destination)
            return 0
        executable._call = call
        return executable

    def test_replay_refreshes_inputs_and_multi_output(self):
        executable = self.executable(outputs=2)
        source = np.arange(8, dtype=np.float32)
        plan = executable.prepare_transfer(self.pool, x=source)
        self.assertEqual(plan.operation_count, 4)
        runtime = self.runtime()
        for repeat in range(3):
            source += 1
            run = runtime.submit_transfer(plan)
            run.wait(3)
            self.assertTrue(run.done)
            np.testing.assert_array_equal(plan.outputs[0], source * 2)
            np.testing.assert_array_equal(plan.outputs[1], source * 3)
        self.assertEqual([r['role'] for r in run.records], ['input:0', 'compute', 'output:0', 'output:1'])
        for attr in ('inputs', 'outputs', 'operation_count'):
            with self.assertRaises(AttributeError): setattr(plan, attr, ())

    def test_capacity_and_invalid_dependency_reject_whole_group(self):
        executable = self.executable()
        source, result = np.ones(8, np.float32), np.full(8, -9, np.float32)
        plan = executable.prepare_transfer(self.pool, x=source, outputs=(result,))
        runtime = self.runtime(max_pending=2)
        with self.assertRaisesRegex(RuntimeError, 'capacity'): runtime.submit_transfer(plan)
        self.assertEqual((runtime._index, len(runtime._pending), plan._events), (0, 0, ()))
        np.testing.assert_array_equal(result, -9)
        runtime = self.runtime()
        foreign = self.runtime().copy(source, np.empty_like(source))
        with self.assertRaisesRegex(ValueError, 'dependencies'): runtime.submit_transfer(plan, after=(foreign,))
        with self.assertRaises(ValueError): runtime.submit_transfer(plan, after=(0,))
        self.assertEqual(runtime._index, 0)
        runtime.submit_transfer(plan).wait(3)

    def test_descriptor_failure_rolls_back_without_publication(self):
        plan = self.executable().prepare_transfer(self.pool, x=np.ones(8, np.float32))
        runtime = self.runtime()
        original = _Operation.__init__
        calls = []
        def initialize(instance, *args, **kwargs):
            calls.append(1)
            if len(calls) == 3: raise MemoryError('descriptor allocation failed')
            original(instance, *args, **kwargs)
        with patch.object(_Operation, '__init__', initialize):
            with self.assertRaisesRegex(MemoryError, 'descriptor'): runtime.submit_transfer(plan)
        self.assertEqual((runtime._index, len(runtime._pending), plan._events), (0, 0, ()))
        self.assertTrue(all(not queue for queue in runtime._queues.values()))
        with patch.object(TransferRun, '__init__', side_effect=MemoryError('result allocation failed')):
            with self.assertRaisesRegex(MemoryError, 'result'): runtime.submit_transfer(plan)
        self.assertEqual((runtime._index, len(runtime._pending), plan._events), (0, 0, ()))
        runtime.submit_transfer(plan).wait(3)

    def test_independent_input_prefetch_progresses_while_compute_runs(self):
        executable = self.executable()
        entered, release = threading.Event(), threading.Event()
        original = executable._call
        calls = []
        def call(*args):
            calls.append(1)
            if len(calls) == 1:
                entered.set()
                if not release.wait(5): raise RuntimeError('test timeout')
            return original(*args)
        executable._call = call
        self.addCleanup(release.set)
        plans = [executable.prepare_transfer(self.pool, x=np.ones(8, np.float32)) for _ in range(2)]
        run = self.runtime().submit_transfers(plans, pipeline=True)
        self.assertTrue(entered.wait(3))
        # Three descriptors precede the second input in the serial API, but
        # lookahead queues it before the first writeback can block the copy lane.
        run.events[2].wait(3)
        self.assertFalse(run.events[1].done)
        release.set()
        run.wait(3)

    def test_independent_prefetch_and_dependent_program_order(self):
        executable = self.executable()
        source = np.arange(8, dtype=np.float32)
        middle, result = np.empty_like(source), np.empty_like(source)
        first = executable.prepare_transfer(self.pool, x=source, outputs=(middle,))
        second = executable.prepare_transfer(self.pool, x=middle, outputs=(result,))
        runtime = self.runtime()
        run = runtime.submit_transfers((first, second), pipeline=True)
        self.assertFalse(run.pipelined)
        run.wait(3)
        np.testing.assert_array_equal(result, source * 4)
        independent = executable.prepare_transfer(self.pool, x=source)
        run = runtime.submit_transfers((first, independent), pipeline=True)
        self.assertTrue(run.pipelined)
        run.wait(3)
        labels = [(row['group'], row['role']) for row in run.records]
        self.assertLess(labels.index((1, 'input:0')), labels.index((0, 'output:0')))
        np.testing.assert_array_equal(independent.outputs[0], source * 2)

    def test_inflight_reuse_fork_metadata_and_duplicate_rejection(self):
        plan = self.executable().prepare_transfer(self.pool, x=np.ones(8, np.float32))
        runtime, other = self.runtime(), self.runtime()
        gate, release = self.blocker(runtime)
        run = runtime.submit_transfer(plan, after=(gate,))
        for target in (runtime, other):
            with self.assertRaisesRegex(RuntimeError, 'in flight'): target.submit_transfer(plan)
        release.set()
        run.wait(3)
        with self.assertRaisesRegex(ValueError, 'twice'): runtime.submit_transfers((plan, plan))
        with self.assertRaises(TypeError): runtime.submit_transfers(())
        with self.assertRaises(TypeError): runtime.submit_transfers((plan,), pipeline=1)
        with patch('aks.transfer.os.getpid', return_value=-1):
            with self.assertRaises(RuntimeError): runtime.submit_transfer(plan)
        plan.inputs[0].shape = (2, 4)
        with self.assertRaisesRegex(ValueError, 'metadata'): runtime.submit_transfer(plan)
        plan.inputs[0].shape = (8,)
        other.submit_transfer(plan).wait(3)

    def test_lifetime_runs_do_not_retain_buffers_and_pool_close_is_safe(self):
        source = np.ones(8, np.float32)
        plan = self.executable().prepare_transfer(self.pool, x=source)
        refs = [weakref.ref(a) for a in (*plan.inputs, *plan.outputs, *plan._call.inputs, *plan._call.outputs)]
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        run = runtime.submit_transfer(plan, after=(gate,))
        self.pool.close()
        del plan, source
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        release.set()
        run.wait(3)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual(self.pool.allocator.used_bytes, 0)

    def test_failure_and_cancellation_do_not_writeback(self):
        for cancel in (False, True):
            source, output = np.ones(8, np.float32), np.full(8, -9, np.float32)
            plan = self.executable().prepare_transfer(self.pool, x=source, outputs=(output,))
            runtime = self.runtime()
            gate, release = self.blocker(runtime)
            run = runtime.submit_transfer(plan, after=(gate,))
            if cancel:
                # Keep workers from draining later events between requests.
                with runtime._condition:
                    self.assertEqual(run.cancel(), 3)
            else: source.shape = (2, 4)
            release.set()
            with self.assertRaises(AsyncExecutionError): run.wait(3)
            self.assertTrue(run.done)
            np.testing.assert_array_equal(output, -9)

    def test_cancellation_count_excludes_events_already_drained(self):
        source, output = np.ones(8, np.float32), np.full(8, -9, np.float32)
        executable = self.executable()
        calls = []
        executable._call = lambda *args: calls.append(args)
        plan = executable.prepare_transfer(self.pool, x=source, outputs=(output,))
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        run = runtime.submit_transfer(plan, after=(gate,))
        first, compute, writeback = run.events
        cancel_first = first.cancel

        def cancel_and_drain():
            requested = cancel_first()
            # The copy lane drains writeback while the compute lane is gated.
            with self.assertRaises(AsyncExecutionError): writeback.wait(3)
            return requested

        with patch.object(first, 'cancel', side_effect=cancel_and_drain):
            self.assertEqual(run.cancel(), 2)
        self.assertFalse(compute.done)
        release.set()
        with self.assertRaises(AsyncExecutionError): run.wait(3)
        self.assertTrue(run.done)
        self.assertEqual(calls, [])
        self.assertEqual([event.record['state'] for event in run.events], ['cancelled'] * 3)
        np.testing.assert_array_equal(output, -9)

    def test_wait_drains_running_compute_even_when_egress_cancelled(self):
        executable = self.executable()
        entered, release = threading.Event(), threading.Event()
        original = executable._call
        def call(*args):
            entered.set()
            if not release.wait(5): raise RuntimeError('test timeout')
            return original(*args)
        executable._call = call
        self.addCleanup(release.set)
        plan = executable.prepare_transfer(self.pool, x=np.ones(8, np.float32))
        runtime = self.runtime()
        run = runtime.submit_transfer(plan)
        self.assertTrue(entered.wait(3))
        self.assertTrue(run.events[-1].cancel())
        with self.assertRaises(TimeoutError): run.wait(.01)
        self.assertFalse(run.done)
        release.set()
        with self.assertRaises(AsyncExecutionError): run.wait(3)
        self.assertTrue(run.done)

    def test_empty_and_inplace_transfers(self):
        runtime = self.runtime()
        for size in (0, 8):
            source = np.ones(size, np.float32)
            plan = self.executable(size).prepare_transfer(self.pool, x=source, outputs=(source,))
            run = runtime.submit_transfer(plan)
            run.wait(3)
            np.testing.assert_array_equal(source, 2)
            records = run.records
            self.assertLessEqual(records[0]['finished_ns'], records[1]['started_ns'])
            self.assertLessEqual(records[1]['finished_ns'], records[2]['started_ns'])

    def test_unsupported_sources_and_partial_allocation_failure(self):
        executable = self.executable()
        with self.assertRaises(TypeError): PreparedTransfer(object(), self.pool)
        with self.assertRaises(TypeError): executable.prepare_transfer(object(), x=np.ones(8, np.float32))
        with self.assertRaises(TypeError): executable.prepare_transfer(self.pool, x=np.ones(16, np.float32)[::2])
        with self.assertRaises(ValueError): executable.prepare_transfer(self.pool, x=np.ones(7, np.float32))
        with self.assertRaises(ValueError): PreparedTransfer(executable, self.pool, dispatch='native', x=np.ones(8, np.float32))
        original = self.pool.zeros
        count = []
        def allocate(*args, **kwargs):
            count.append(1)
            if len(count) == 3: raise MemoryError('budget exhausted')
            return original(*args, **kwargs)
        with patch.object(self.pool, 'zeros', side_effect=allocate):
            with self.assertRaises(MemoryError): executable.prepare_transfer(self.pool, x=np.ones(8, np.float32))
        gc.collect()
        self.assertEqual(self.pool.stats['live_bytes'], 0)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1' and os.environ.get('AKS_MEMORY_TESTS') == '1',
                     'requires scheduled native NUMA environment')
class NativeTransferTests(unittest.TestCase):
    def test_both_backends_serial_and_managed_policies(self):
        cpus = sorted(os.sched_getaffinity(0))[:4]
        nodes = MemoryTopology.host().nodes
        host = NumaBufferPool(NumaAllocator(nodes[0].node, budget_bytes=16 * 1024 * 1024))
        stage = NumaBufferPool(NumaAllocator(nodes[-1].node, budget_bytes=16 * 1024 * 1024))
        with tempfile.TemporaryDirectory() as directory, host, stage:
            compiler = Compiler(cache_dir=directory)
            a, b = input_tensor('a', (19, 13)), input_tensor('b', (13, 23))
            with NativePool(2, cpus=cpus[2:], compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    for policy in ('serial', 'caller', 'static', 'dynamic'):
                        parallel = policy != 'serial'
                        schedule = Schedule(matrix_engine='sme', threads=2 if parallel else 1,
                            task_rows=16 if parallel else 0, task_policy=policy if parallel else 'dynamic',
                            tile=(pool.target.sme_bits // 32, pool.target.sme_bits // 16, 32))
                        executable = compiler.build(Kernel('transfer_gemm', a @ b), backend=backend,
                                                    schedule=schedule, pool=pool if parallel else None)
                        with AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1], max_pending=24) as runtime:
                            for cycle in range(3):
                                plans, expected = [], []
                                for index in range(3):
                                    av, bv = host.zeros((19, 13)), host.zeros((13, 23))
                                    av[:] = np.arange(av.size).reshape(av.shape) / 100 + cycle + index
                                    bv[:] = np.arange(bv.size).reshape(bv.shape) / 100
                                    output = host.zeros((19, 23))
                                    options = dict(buffer_checks='native', dispatch='native') if parallel else {}
                                    plans.append(executable.prepare_transfer(stage, a=av, b=bv, outputs=(output,), **options))
                                    expected.append(av.astype(np.float64) @ bv.astype(np.float64))
                                run = runtime.submit_transfers(plans, pipeline=True)
                                run.wait(10)
                                for plan, reference in zip(plans, expected):
                                    np.testing.assert_allclose(plan.outputs[0], reference, rtol=2e-5, atol=1e-5)
                                del plans, plan, av, bv, output
                                gc.collect()
                                self.assertEqual(host.stats['live_bytes'], 0)
                                self.assertEqual(stage.stats['live_bytes'], 0)
                self.assertGreater(stage.stats['hits'], 0)
        self.assertEqual(host.allocator.used_bytes, 0)
        self.assertEqual(stage.allocator.used_bytes, 0)


if __name__ == '__main__': unittest.main()
