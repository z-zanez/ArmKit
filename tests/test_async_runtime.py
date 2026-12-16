import ctypes
import gc
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import AsyncExecutionError, AsyncRuntime, Kernel, Schedule, Target, input_tensor
from aks.async_runtime import _Operation
from aks.pool import PreparedSequence
from aks.runtime import Compiler, Executable, PreparedCall


def prepared_stub(inputs, outputs, action):
    def invoke(*args):
        action()
        return 0
    executable = SimpleNamespace(_check_target=lambda target=None: None, _call=invoke)
    return PreparedCall(executable, tuple(inputs), tuple(outputs), np.empty(0, np.uint8))


class AsyncRuntimeTests(unittest.TestCase):
    def setUp(self):
        local = threading.local()
        def set_affinity(pid, cpus): local.cpus = set(cpus)
        def get_affinity(pid): return getattr(local, 'cpus', {0, 1, 2, 3})
        for item in (patch('aks.async_runtime.platform', SimpleNamespace(system=lambda: 'Linux')),
                     patch('aks.async_runtime.os.sched_getaffinity', side_effect=get_affinity, create=True),
                     patch('aks.async_runtime.os.sched_setaffinity', side_effect=set_affinity, create=True)):
            item.start()
            self.addCleanup(item.stop)

    def runtime(self, **kwargs):
        runtime = AsyncRuntime(copy_cpu=0, compute_cpu=1, **kwargs)
        self.addCleanup(runtime.close)
        return runtime

    def blocker(self, runtime):
        entered, release = threading.Event(), threading.Event()
        def work():
            entered.set()
            if not release.wait(10): raise RuntimeError('test gate timed out')
        event = runtime.submit(prepared_stub((), (), work))
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(2))
        return event, release

    def test_copy_compute_copy_dependencies_and_timeline(self):
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        source = np.arange(32, dtype=np.float32)
        staging, output, host = np.empty_like(source), np.empty_like(source), np.empty_like(source)
        first = runtime.copy(source, staging, after=(gate,))
        compute = runtime.submit(prepared_stub((staging,), (output,), lambda: np.multiply(staging, 3, out=output)))
        last = runtime.copy(output, host)
        self.assertIn(first.record['index'], compute.record['dependencies'])
        self.assertIn(compute.record['index'], last.record['dependencies'])
        release.set()
        last.wait(3)
        runtime.synchronize(3)
        np.testing.assert_array_equal(host, source * 3)
        self.assertLessEqual(first.record['finished_ns'], compute.record['started_ns'])
        self.assertLessEqual(compute.record['finished_ns'], last.record['started_ns'])
        self.assertEqual(last.record['bytes'], 128)
        self.assertEqual(runtime.workers['copy']['cpu'], 0)
        self.assertEqual(runtime.workers['compute']['cpu'], 1)

    def test_independent_lanes_overlap_and_capacity(self):
        runtime = self.runtime(max_pending=2)
        gate, release = self.blocker(runtime)
        source, target = np.arange(10, dtype=np.int64), np.empty(10, np.int64)
        copy = runtime.copy(source, target)
        copy.wait(2)
        self.assertFalse(gate.done)
        np.testing.assert_array_equal(source, target)
        queued = runtime.copy(source, target, after=(gate,))
        with self.assertRaisesRegex(RuntimeError, 'capacity'): runtime.copy(source, target)
        with self.assertRaises(TimeoutError): queued.wait(0.001)
        with self.assertRaises(TimeoutError): runtime.synchronize(0.001)
        release.set()
        queued.wait(2)
        self.assertLess(copy.record['started_ns'], gate.record['finished_ns'])

    def test_write_after_read_and_write_hazards(self):
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        source, staging, output = np.ones(8), np.zeros(8), np.zeros(8)
        reader = runtime.submit(prepared_stub((source,), (output,), lambda: np.copyto(output, source)))
        writer = runtime.copy(staging, source)
        self.assertIn(reader.record['index'], writer.record['dependencies'])
        second_writer = runtime.submit(prepared_stub((), (source,), lambda: source.fill(4)))
        self.assertIn(writer.record['index'], second_writer.record['dependencies'])
        release.set()
        second_writer.wait(3)
        np.testing.assert_array_equal(output, 1)
        np.testing.assert_array_equal(source, 4)

    def test_metadata_change_fails_before_writing_and_poison_propagates(self):
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        source, output = np.ones(8), np.full(8, -9.)
        copy = runtime.copy(source, output, after=(gate,))
        later = runtime.submit(prepared_stub((output,), (), lambda: None), after=(copy,))
        source.shape = (2, 4)
        release.set()
        with self.assertRaisesRegex(AsyncExecutionError, 'metadata'): copy.wait(3)
        with self.assertRaises(AsyncExecutionError): later.wait(3)
        with self.assertRaises(AsyncExecutionError): runtime.synchronize()
        np.testing.assert_array_equal(output, -9)
        with self.assertRaises(AsyncExecutionError): runtime.copy(np.ones(8), output)

    def test_queued_cancellation_drains_without_writes(self):
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        source, output = np.ones(8), np.full(8, -9.)
        event = runtime.copy(source, output, after=(gate,))
        self.assertTrue(event.cancel())
        with self.assertRaises(AsyncExecutionError): event.wait(3)
        self.assertFalse(event.cancel())
        self.assertFalse(gate.cancel())
        np.testing.assert_array_equal(output, -9)
        release.set()
        gate.wait(3)

    def test_events_release_arrays_even_on_failure(self):
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        source, output = np.ones(8), np.empty(8)
        refs = weakref.ref(source), weakref.ref(output)
        event = runtime.copy(source, output, after=(gate,))
        del source, output
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        release.set()
        event.wait(3)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))

    def test_failure_event_does_not_retain_traceback_buffers(self):
        runtime = self.runtime()
        source = np.ones(8)
        reference = weakref.ref(source)
        def fail(): raise ValueError('test failure')
        call = prepared_stub((source,), (), fail)
        event = runtime.submit(call)
        del call, source
        with self.assertRaises(AsyncExecutionError): event.wait(3)
        gc.collect()
        self.assertIsNone(reference())

    def test_close_drains_and_rejects_new_work(self):
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        done = threading.Event()
        closer = threading.Thread(target=lambda: (runtime.close(), done.set()))
        closer.start()
        self.assertFalse(done.wait(0.02))
        release.set()
        closer.join(3)
        self.assertTrue(done.is_set())
        with self.assertRaises(RuntimeError): runtime.copy(np.ones(8), np.zeros(8))
        runtime.close()

    def test_copy_validation_foreign_events_and_fork(self):
        runtime = self.runtime()
        other = self.runtime()
        a, b = np.ones(8), np.zeros(8)
        event = other.copy(a, b)
        for source, target in ((a, b[:7]), (a, b.astype(np.float32)), (a, a)):
            with self.assertRaises(ValueError): runtime.copy(source, target)
        for source, target in ((a[::2], b[::2]), (a.astype(object), b.astype(object))):
            with self.assertRaises(TypeError): runtime.copy(source, target)
        b.flags.writeable = False
        with self.assertRaises(ValueError): runtime.copy(a, b)
        b.flags.writeable = True
        with self.assertRaises(ValueError): runtime.copy(a, b, after=(event,))
        with self.assertRaises(TypeError): runtime.submit(lambda: None)
        with patch('aks.async_runtime.os.getpid', return_value=-1):
            with self.assertRaises(RuntimeError): runtime.copy(a, b)
            with self.assertRaises(RuntimeError): event.wait()

    def test_scalar_empty_and_readonly_inputs(self):
        runtime = self.runtime()
        for shape in ((), (0,), (2, 0), (3, 2)):
            a, b = np.ones(shape, np.int8), np.zeros(shape, np.int8)
            a.flags.writeable = False
            runtime.copy(a, b).wait(2)
            np.testing.assert_array_equal(a, b)

    def test_initialization_validation(self):
        for kwargs in (dict(copy_cpu=0, compute_cpu=0), dict(copy_cpu=0, compute_cpu=4),
                       dict(copy_cpu=False, compute_cpu=1), dict(copy_cpu=0, compute_cpu=1, max_pending=0)):
            with self.assertRaises(ValueError): AsyncRuntime(**kwargs)
        with patch('aks.async_runtime.os.sched_setaffinity', side_effect=OSError('test affinity')):
            with self.assertRaisesRegex(AsyncExecutionError, 'affinity'):
                AsyncRuntime(copy_cpu=0, compute_cpu=1)

    def test_pool_caller_scope_restores_service_cpu_and_rejects_budget_expansion(self):
        runtime = self.runtime()
        seen = []
        plan = PreparedSequence.__new__(PreparedSequence)
        plan._pool = SimpleNamespace(cpus=(2, 3))
        plan._calls = ()
        with patch.object(PreparedSequence, '__call__', lambda self: seen.append(os.sched_getaffinity(0))):
            runtime.submit(plan).wait(3)
        runtime.submit(prepared_stub((), (), lambda: seen.append(os.sched_getaffinity(0)))).wait(3)
        self.assertEqual(seen, [{2}, {1}])
        plan._pool = SimpleNamespace(cpus=(2, 9))
        with self.assertRaisesRegex(ValueError, 'budget'): runtime.submit(plan)

    def test_caller_scope_restoration_after_failure(self):
        runtime = self.runtime()
        plan = PreparedSequence.__new__(PreparedSequence)
        plan._pool = SimpleNamespace(cpus=(2, 3))
        plan._calls = ()
        original_set = os.sched_setaffinity
        restored = threading.Event()
        def set_affinity(pid, cpus):
            original_set(pid, cpus)
            if set(cpus) == {1}: restored.set()
        def fail(self): raise ValueError('caller task failed')
        with patch.object(PreparedSequence, '__call__', fail), \
             patch('aks.async_runtime.os.sched_setaffinity', side_effect=set_affinity):
            event = runtime.submit(plan)
            with self.assertRaisesRegex(AsyncExecutionError, 'caller task failed'): event.wait(3)
        self.assertTrue(restored.is_set())


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeAsyncTests(unittest.TestCase):
    def test_prepared_pool_plans_and_service_cpu_budget(self):
        from aks.pool import NativePool
        cpus = sorted(os.sched_getaffinity(0))[:4]
        self.assertEqual(len(cpus), 4)
        with tempfile.TemporaryDirectory() as directory:
            compiler = Compiler(cache_dir=directory)
            x = input_tensor('x', (17,))
            executable = compiler.build(Kernel('async_pool_pointwise', x * 2 + 1))
            with NativePool(2, cpus=cpus[2:], compiler=compiler) as pool:
                for kind in ('batch', 'sequence', 'stages', 'caller-stages'):
                    a, b, c = np.ones(17, np.float32), np.empty(17, np.float32), np.empty(17, np.float32)
                    first = executable.prepare(x=a, outputs=(b,))
                    second = executable.prepare(x=b, outputs=(c,))
                    if kind == 'batch': plan = pool.prepare((first,))
                    elif kind == 'sequence': plan = pool.prepare_sequence((first, second))
                    else: plan = pool.prepare_stages(((first,), (second,)),
                        policies=('caller', 'dynamic') if kind == 'caller-stages' else None)
                    result = np.empty_like(a)
                    with AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1]) as runtime:
                        runtime.submit(plan)
                        runtime.copy(b if kind == 'batch' else c, result).wait(10)
                        np.testing.assert_array_equal(result, 3 if kind == 'batch' else 7)
                    with AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[2]) as conflict:
                        with self.assertRaisesRegex(ValueError, 'overlap'): conflict.submit(plan)

    def test_native_compute_releases_gil_and_copy_progresses(self):
        with tempfile.TemporaryDirectory() as directory:
            compiler = Compiler(cache_dir=directory)
            source = Path(__file__).with_name('native_entry_probe.c')
            library = Path(directory) / 'async-probe.so'
            subprocess.run([compiler.identity['compiler'], *compiler.toolchain.flags,
                            '-O2', '-std=c11', '-shared', '-fPIC', str(source), '-o', str(library)],
                           check=True, capture_output=True, text=True, timeout=120)
            executable = Executable(Kernel('async_probe', input_tensor('x', (1,)) + 1), library,
                                    {'metadata': {'target': None, 'workspace_bytes': 0}})
            handle = executable._handle
            for name in ('aks_probe_arm', 'aks_probe_release', 'aks_probe_entered'):
                getattr(handle, name).argtypes = []
                getattr(handle, name).restype = ctypes.c_int
            cpus = sorted(os.sched_getaffinity(0))[:2]
            with AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1]) as runtime:
                handle.aks_probe_arm()
                compute = runtime.submit(executable.prepare(x=np.ones(1, np.float32)))
                try:
                    self.assertEqual(handle.aks_probe_entered(), 1)
                    source, target = np.arange(65536, dtype=np.float32), np.empty(65536, np.float32)
                    copy = runtime.copy(source, target)
                    copy.wait(5)
                    self.assertFalse(compute.done)
                    np.testing.assert_array_equal(source, target)
                finally: handle.aks_probe_release()
                compute.wait(5)

    @unittest.skipUnless(os.environ.get('AKS_MEMORY_TESTS') == '1', 'requires NUMA allocation')
    def test_pooled_cross_node_gemm_both_backends(self):
        from aks import MemoryTopology, NumaAllocator, NumaBufferPool
        nodes = MemoryTopology.host().nodes
        cpus = sorted(os.sched_getaffinity(0))[:2]
        first = NumaAllocator(nodes[0].node, budget_bytes=1024 * 1024)
        last = NumaAllocator(nodes[-1].node, budget_bytes=1024 * 1024)
        target = Target.host()
        with tempfile.TemporaryDirectory() as directory, NumaBufferPool(first) as host, NumaBufferPool(last) as device:
            compiler = Compiler(cache_dir=directory)
            x, y = input_tensor('x', (17, 13)), input_tensor('y', (13, 19))
            for backend in ('llvm', 'c'):
                executable = compiler.build(Kernel('async_gemm', x @ y), backend=backend,
                    schedule=Schedule(matrix_engine='sme', tile=(target.sme_bits // 32, target.sme_bits // 16, 32)))
                with AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1]) as runtime:
                    for repeat in range(4):
                        a, b = host.zeros((17, 13)), host.zeros((13, 19))
                        a[:] = np.arange(221).reshape(17, 13) / 100 + repeat
                        b[:] = np.arange(247).reshape(13, 19) / 100
                        expected = a.astype(np.float64) @ b.astype(np.float64)
                        packed_a, packed_b = device.zeros(a.shape), device.zeros(b.shape)
                        output, host_output = device.zeros((17, 19)), host.zeros((17, 19))
                        scratch = device.zeros(executable.workspace_bytes, np.uint8)
                        runtime.copy(a, packed_a)
                        runtime.copy(b, packed_b)
                        prepared = executable.prepare(x=packed_a, y=packed_b, outputs=(output,), workspace=scratch)
                        runtime.submit(prepared)
                        done = runtime.copy(output, host_output)
                        del a, b, packed_a, packed_b, scratch, output, prepared
                        done.wait(10)
                        np.testing.assert_allclose(host_output, expected, rtol=2e-5, atol=1e-6)
                        del host_output
                        gc.collect()
                        self.assertEqual(host.stats['live_bytes'], 0)
                        self.assertEqual(device.stats['live_bytes'], 0)
                self.assertGreater(device.stats['hits'], 0)
        self.assertEqual(first.used_bytes, 0)
        self.assertEqual(last.used_bytes, 0)


if __name__ == '__main__': unittest.main()
