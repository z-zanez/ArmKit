import gc
import threading
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import AsyncExecutionError, PreparedTransferGraph
from aks.async_runtime import TransferRun, _Operation
from aks.transfer_graph import _layout, _merge, _subtract
import test_transfer as transfer_tests


class TransferGraphTests(unittest.TestCase):
    setUp = transfer_tests.TransferTests.setUp
    executable = transfer_tests.TransferTests.executable
    runtime = transfer_tests.TransferTests.runtime
    blocker = transfer_tests.TransferTests.blocker

    def chain(self, *, size=8, length=2, budget=65536):
        source = np.arange(size, dtype=np.float32)
        arrays = [source] + [np.full(size, -1, np.float32) for _ in range(length)]
        executable = self.executable(size)
        calls = tuple(executable.prepare(x=a, outputs=(b,)) for a, b in zip(arrays, arrays[1:]))
        return PreparedTransferGraph(calls, self.pool, max_staging_bytes=budget), arrays

    def test_chain_refreshes_and_keeps_intermediate_resident(self):
        graph, arrays = self.chain()
        runtime = self.runtime()
        self.assertEqual(len(graph.segments), 1)
        self.assertEqual(graph.copy_bytes, 3 * arrays[0].nbytes)
        self.assertEqual(graph.operation_count, 5)
        for repeat in range(3):
            arrays[0] += 1
            run = runtime.submit_transfer_graph(graph)
            run.wait(3)
            for i, array in enumerate(arrays[1:], 1):
                np.testing.assert_array_equal(array, arrays[0] * 2 ** i)
            self.assertEqual(sum(r['bytes'] for r in run.records), graph.copy_bytes)
        computes = [s.call for s in graph._steps if s.call is not None]
        self.assertIs(computes[0].outputs[0], computes[1].inputs[0])

    def test_branch_reuses_input_and_written_value(self):
        x, middle, left, right = (np.ones(8, np.float32) for _ in range(4))
        executable = self.executable()
        calls = [executable.prepare(x=a, outputs=(b,)) for a, b in
                 ((x, middle), (middle, left), (middle, right))]
        graph = PreparedTransferGraph(calls, self.pool, max_staging_bytes=4096)
        self.runtime().submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(left, 4)
        np.testing.assert_array_equal(right, 4)
        self.assertEqual(graph.copy_bytes, x.nbytes * 4)

    def test_overwrites_and_read_before_write_preserve_order(self):
        x, y, before, after = (np.full(8, v, np.float32) for v in (3, 5, -1, -1))
        executable = self.executable()
        calls = [executable.prepare(x=a, outputs=(b,)) for a, b in
                 ((x, before), (y, x), (x, after), (x, x))]
        graph = PreparedTransferGraph(calls, self.pool, max_staging_bytes=4096)
        self.runtime().submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(before, 6)
        np.testing.assert_array_equal(after, 20)
        np.testing.assert_array_equal(x, 20)

    def test_partial_aliases_keep_offsets_and_only_write_output_ranges(self):
        base = np.arange(24, dtype=np.float32)
        expected = base.copy()
        source = np.full(8, 3, np.float32)
        out = np.empty(8, np.float32)
        executable = self.executable()
        calls = (executable.prepare(x=source, outputs=(base[4:12],)),
                 executable.prepare(x=base[8:16], outputs=(out,)))
        expected[4:12] = source * 2
        graph = PreparedTransferGraph(calls, self.pool, max_staging_bytes=4096)
        self.runtime().submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(base, expected)
        np.testing.assert_array_equal(out, expected[8:16] * 2)
        computes = [s.call for s in graph._steps if s.call is not None]
        self.assertEqual(computes[1].inputs[0].ctypes.data - computes[0].outputs[0].ctypes.data, 16)

    def test_capacity_splits_and_recycles_same_arena(self):
        graph, arrays = self.chain(size=400, length=4, budget=4096)
        self.assertEqual(len(graph.segments), 4)
        self.assertEqual(graph.staging_bytes, 4096)
        self.assertEqual(self.pool.stats['live_bytes'], 4096)
        runtime = self.runtime(max_pending=graph.operation_count)
        for _ in range(2):
            arrays[0] += 1
            run = runtime.submit_transfer_graph(graph)
            run.wait(3)
            for i, array in enumerate(arrays[1:], 1):
                np.testing.assert_array_equal(array, arrays[0] * 2 ** i)
        for previous, current in zip(run.records, run.records[1:]):
            if current['role'].startswith('input'):
                self.assertLessEqual(previous['finished_ns'], current['started_ns'])

    def test_capacity_preflight_has_no_allocations_or_execution(self):
        with patch.object(self.pool, 'zeros', side_effect=AssertionError('allocated')):
            with self.assertRaisesRegex(MemoryError, 'capacity'):
                self.chain(size=600, budget=4096)
        for budget in (-1, True, 3.5):
            with self.assertRaises(ValueError):
                self.chain(budget=budget)
        with self.assertRaises(TypeError): PreparedTransferGraph((), self.pool, max_staging_bytes=4096)

    def test_shared_scratch_and_repeated_calls(self):
        executable = self.executable()
        executable.workspace_bytes = 512
        x = np.ones(8, np.float32)
        call = executable.prepare(x=x, outputs=(x,))
        graph = PreparedTransferGraph((call, call), self.pool, max_staging_bytes=4096)
        self.runtime().submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(x, 4)
        compute = [s.call for s in graph._steps if s.call is not None]
        self.assertEqual(compute[0].workspace.ctypes.data, compute[1].workspace.ctypes.data)
        self.assertFalse(np.shares_memory(compute[0].workspace, compute[0].inputs[0]))

    def test_rejects_cross_call_scratch_alias_and_noncontiguous(self):
        executable = self.executable()
        x, y = np.ones(8, np.float32), np.empty(8, np.float32)
        first = executable.prepare(x=x, outputs=(y,))
        second = executable.prepare(x=y, workspace=x)
        with self.assertRaisesRegex(ValueError, 'workspace'):
            PreparedTransferGraph((first, second), self.pool, max_staging_bytes=4096)
        call = executable.prepare(x=np.ones(16, np.float32)[::2])
        with self.assertRaisesRegex(TypeError, 'contiguous'):
            PreparedTransferGraph((call,), self.pool, max_staging_bytes=4096)

    def test_independent_upload_overlaps_prior_compute(self):
        executable = self.executable()
        entered, release = threading.Event(), threading.Event()
        original = executable._call
        def invoke(*args):
            entered.set()
            if not release.wait(5): raise RuntimeError('test timeout')
            return original(*args)
        executable._call = invoke
        self.addCleanup(release.set)
        calls = (executable.prepare(x=np.ones(8, np.float32)),
                 self.executable().prepare(x=np.full(8, 3, np.float32)))
        graph = PreparedTransferGraph(calls, self.pool, max_staging_bytes=4096)
        run = self.runtime().submit_transfer_graph(graph)
        self.assertTrue(entered.wait(3))
        run.events[2].wait(3)
        self.assertFalse(run.events[1].done)
        release.set()
        run.wait(3)
        np.testing.assert_array_equal(calls[1].outputs[0], 6)

    def test_atomic_queue_failure_and_descriptor_rollback(self):
        graph, arrays = self.chain()
        runtime = self.runtime(max_pending=graph.operation_count - 1)
        with self.assertRaisesRegex(RuntimeError, 'capacity'): runtime.submit_transfer_graph(graph)
        self.assertEqual((runtime._index, graph._events), (0, ()))
        runtime = self.runtime()
        for target in (_Operation, TransferRun):
            with patch.object(target, '__init__', side_effect=MemoryError('allocation')):
                with self.assertRaises(MemoryError): runtime.submit_transfer_graph(graph)
            self.assertEqual((runtime._index, graph._events), (0, ()))
        runtime.submit_transfer_graph(graph).wait(3)

    def test_inflight_fork_and_original_metadata_checks(self):
        graph, arrays = self.chain()
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        run = runtime.submit_transfer_graph(graph, after=(gate,))
        with self.assertRaisesRegex(RuntimeError, 'in flight'): self.runtime().submit_transfer_graph(graph)
        arrays[0].shape = (2, 4)
        release.set()
        with self.assertRaisesRegex(AsyncExecutionError, 'metadata'): run.wait(3)
        arrays[0].shape = (8,)
        with patch('aks.transfer_graph.os.getpid', return_value=-1):
            with self.assertRaisesRegex(RuntimeError, 'after fork'): graph._validate()

    def test_cancel_and_lifetime_release_after_completion(self):
        graph, arrays = self.chain()
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        run = runtime.submit_transfer_graph(graph, after=(gate,))
        refs = [weakref.ref(a) for a in arrays]
        del arrays, graph
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        self.assertGreater(self.pool.stats['live_bytes'], 0)
        run.cancel()
        release.set()
        with self.assertRaises(AsyncExecutionError): run.wait(3)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual(self.pool.stats['live_bytes'], 0)

    def test_external_runtime_hazards_order_upload_and_writeback(self):
        graph, arrays = self.chain()
        runtime = self.runtime()
        source = np.full_like(arrays[0], 5)
        runtime.copy(source, arrays[0])
        run = runtime.submit_transfer_graph(graph)
        result = np.empty_like(source)
        runtime.copy(arrays[-1], result).wait(3)
        run.wait(3)
        np.testing.assert_array_equal(result, 20)

    def test_empty_tensors_have_compute_completion_and_no_pool_lease(self):
        graph, _ = self.chain(size=0, budget=0)
        self.assertEqual((graph.staging_bytes, graph.copy_bytes, graph.operation_count), (0, 0, 2))
        run = self.runtime().submit_transfer_graph(graph)
        run.wait(3)
        first, second = run.records
        self.assertIn(first['index'], second['dependencies'])

    def test_interval_difference_and_merge(self):
        self.assertEqual(_merge([(4, 8), (0, 4), (2, 2), (10, 11)]), [(0, 8), (10, 11)])
        self.assertEqual(_subtract([(0, 12)], [(2, 4), (8, 20)]), [(0, 2), (4, 8)])
        self.assertEqual(_subtract([(3, 4)], [(0, 8)]), [])

    def test_randomized_overlapping_programs_match_ordered_reference(self):
        rng = np.random.default_rng(17419)
        for trial in range(40):
            base = rng.integers(-2, 3, 64).astype(np.float32)
            expected = base.copy()
            calls = []
            for _ in range(8):
                source, target = rng.integers(0, 15, 2) * 4
                calls.append(self.executable(4).prepare(x=base[source:source + 4],
                                                       outputs=(base[target:target + 4],)))
                expected[target:target + 4] = expected[source:source + 4] * 2
            graph = PreparedTransferGraph(calls, self.pool, max_staging_bytes=4096)
            self.runtime(max_pending=64).submit_transfer_graph(graph).wait(3)
            np.testing.assert_array_equal(base, expected, err_msg=f'trial {trial}')

    def test_failure_does_not_write_back_incomplete_segment(self):
        graph, arrays = self.chain()
        executable = graph.original_calls[0].executable
        executable._call = lambda *args: 3
        with self.assertRaisesRegex(AsyncExecutionError, 'status 3'):
            self.runtime().submit_transfer_graph(graph).wait(3)
        for a in arrays[1:]: np.testing.assert_array_equal(a, -1)

    def test_replay_after_pool_close_and_readonly_source(self):
        graph, arrays = self.chain()
        arrays[0].flags.writeable = False
        with self.assertRaisesRegex(ValueError, 'metadata'): graph._validate()
        arrays[0].flags.writeable = True
        self.pool.close()
        self.runtime().submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(arrays[-1], arrays[0] * 4)

    def test_component_offsets_preserve_mixed_dtype_alignment(self):
        from types import SimpleNamespace
        backing = np.zeros(128, np.uint8)
        a = backing[4:36].view(np.float32)
        b = backing[8:40].view(np.float64)
        call = SimpleNamespace(inputs=(a, b), outputs=(), executable=SimpleNamespace(workspace_bytes=0))
        _, components, offsets, _, _ = _layout((call,))
        self.assertEqual(len(components), 1)
        start = components[0][0]
        for array in (a, b):
            offset = offsets[0] + array.ctypes.data - start
            self.assertEqual(offset % array.dtype.alignment, 0)


if __name__ == '__main__':
    unittest.main()
