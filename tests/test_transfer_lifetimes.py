import ctypes
import gc
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import AsyncExecutionError, PreparedTransferGraph
from aks.transfer_graph import _component_lifetimes, _layout
import test_transfer as transfer_tests


class TransferLifetimeTests(unittest.TestCase):
    setUp = transfer_tests.TransferTests.setUp
    executable = transfer_tests.TransferTests.executable
    runtime = transfer_tests.TransferTests.runtime
    blocker = transfer_tests.TransferTests.blocker

    def chain(self, length=4, size=400, budget=4096):
        arrays = [np.arange(size, dtype=np.float32)] + [np.full(size, -1, np.float32) for _ in range(length)]
        executable = self.executable(size)
        calls = tuple(executable.prepare(x=a, outputs=(b,)) for a, b in zip(arrays, arrays[1:]))
        graph = PreparedTransferGraph(calls, self.pool, max_staging_bytes=budget, reuse_storage=True)
        return graph, arrays

    def assert_disjoint_lifetimes(self, graph):
        for entries in graph.storage_lifetimes:
            for i, (first, last, offset, size) in enumerate(entries):
                for other_first, other_last, other_offset, other_size in entries[:i]:
                    if max(first, other_first) <= min(last, other_last):
                        self.assertFalse(max(offset, other_offset) < min(offset + size, other_offset + other_size))

    def test_long_chain_fits_one_segment_and_preserves_public_intermediates(self):
        graph, arrays = self.chain(length=8)
        self.assertTrue(graph.reuse_storage)
        self.assertEqual(len(graph.segments), 1)
        self.assertEqual(graph.staging_bytes, 4096)
        self.assertEqual(graph.copy_bytes, 9 * arrays[0].nbytes)
        self.assert_disjoint_lifetimes(graph)
        runtime = self.runtime(max_pending=graph.operation_count)
        for _ in range(3):
            arrays[0] += 1
            run = runtime.submit_transfer_graph(graph)
            run.wait(3)
            for i, array in enumerate(arrays): np.testing.assert_array_equal(array, arrays[0] * 2 ** i)
        self.assertTrue(any(r['role'].startswith('output:') and r['group'] < 7 for r in run.records))

    def test_peak_budget_rejects_before_allocation(self):
        with patch.object(self.pool, 'zeros', side_effect=AssertionError('allocated')):
            with self.assertRaisesRegex(MemoryError, 'capacity'): self.chain(size=600)
        for value in (1, None, 'true'):
            call = self.executable().prepare(x=np.ones(8, np.float32))
            with self.assertRaisesRegex(TypeError, 'bool'):
                PreparedTransferGraph((call,), self.pool, max_staging_bytes=4096, reuse_storage=value)

    def test_equal_sizes_with_different_address_offsets_do_not_fragment(self):
        calls = []
        backings = [np.zeros(512, np.float32) for _ in range(9)]
        arrays = []
        for i, backing in enumerate(backings):
            offset = ((i * 4 - backing.ctypes.data) % 64) // 4
            arrays.append(backing[offset:offset + 400])
        executable = self.executable(400)
        for a, b in zip(arrays, arrays[1:]): calls.append(executable.prepare(x=a, outputs=(b,)))
        graph = PreparedTransferGraph(calls, self.pool, max_staging_bytes=4096, reuse_storage=True)
        self.assertEqual(len(graph.segments), 1)
        self.assertEqual(graph.staging_bytes, 4096)
        self.assert_disjoint_lifetimes(graph)
        arrays[0][:] = 1
        self.runtime(max_pending=32).submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(arrays[-1], 256)

    def test_reused_output_slot_waits_for_writeback_completion(self):
        graph, arrays = self.chain()
        entered, release = threading.Event(), threading.Event()
        original = ctypes.memmove
        def copy(destination, source, count):
            if destination == arrays[1].ctypes.data:
                entered.set()
                if not release.wait(5): raise RuntimeError('copy gate timed out')
            return original(destination, source, count)
        self.addCleanup(release.set)
        with patch('aks.async_runtime.ctypes.memmove', side_effect=copy):
            run = self.runtime(max_pending=32).submit_transfer_graph(graph)
            self.assertTrue(entered.wait(3))
            later = [r for r in run.records if r['role'] == 'compute' and r['group'] >= 2]
            self.assertTrue(all(r['state'] == 'queued' for r in later))
            release.set()
            run.wait(3)
        np.testing.assert_array_equal(arrays[-1], arrays[0] * 16)

    def test_readonly_inputs_and_partial_aliases_have_full_component_lifetime(self):
        base = np.arange(32, dtype=np.float32)
        source = np.full(8, 2, np.float32)
        source.flags.writeable = False
        out = np.empty(8, np.float32)
        other = np.empty(8, np.float32)
        executable = self.executable()
        calls = (executable.prepare(x=source, outputs=(base[4:12],)),
                 executable.prepare(x=source, outputs=(other,)),
                 executable.prepare(x=base[8:16], outputs=(out,)))
        expected = base.copy()
        expected[4:12] = source * 2
        graph = PreparedTransferGraph(calls, self.pool, max_staging_bytes=4096, reuse_storage=True)
        self.runtime(max_pending=32).submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(base, expected)
        np.testing.assert_array_equal(out, expected[8:16] * 2)
        _, components, _, _, _ = _layout(calls, reuse_storage=True)
        lifetimes = _component_lifetimes(calls, components)
        index = next(i for i, (_, _, members) in enumerate(components) if any(a is calls[0].outputs[0] for a in members))
        self.assertEqual(lifetimes[index], (0, 2))
        self.assert_disjoint_lifetimes(graph)

    def test_branch_reuse_and_overwrite_gap_remain_live(self):
        arrays = [np.full(400, i + 1, np.float32) for i in range(5)]
        a, b, c, d, e = arrays
        executable = self.executable(400)
        calls = [executable.prepare(x=x, outputs=(y,)) for x, y in
                 ((a, b), (b, c), (a, d), (b, b), (b, e))]
        graph = PreparedTransferGraph(calls, self.pool, max_staging_bytes=16384, reuse_storage=True)
        self.runtime(max_pending=32).submit_transfer_graph(graph).wait(3)
        for array, value in zip(arrays, (1, 4, 4, 2, 8)): np.testing.assert_array_equal(array, value)
        self.assert_disjoint_lifetimes(graph)

    def test_random_alias_and_mutation_programs(self):
        rng = np.random.default_rng(28463)
        for trial in range(80):
            base = rng.integers(-2, 3, 64).astype(np.float32)
            expected = base.copy()
            calls = []
            for _ in range(10):
                source, destination = rng.integers(0, 15, 2) * 4
                calls.append(self.executable(4).prepare(x=base[source:source + 4], outputs=(base[destination:destination + 4],)))
                expected[destination:destination + 4] = expected[source:source + 4] * 2
            graph = PreparedTransferGraph(calls, self.pool, max_staging_bytes=4096, reuse_storage=True)
            self.runtime(max_pending=64).submit_transfer_graph(graph).wait(3)
            np.testing.assert_array_equal(base, expected, err_msg=str(trial))
            self.assert_disjoint_lifetimes(graph)

    def test_failure_retains_completed_writebacks_without_early_reuse(self):
        graph, arrays = self.chain()
        executable = graph.original_calls[0].executable
        original = executable._call
        count = 0
        def call(*args):
            nonlocal count
            count += 1
            return 3 if count == 3 else original(*args)
        executable._call = call
        with self.assertRaisesRegex(AsyncExecutionError, 'status 3'):
            self.runtime(max_pending=32).submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(arrays[1], arrays[0] * 2)
        np.testing.assert_array_equal(arrays[-1], -1)
        del graph
        gc.collect()
        self.assertEqual(self.pool.stats['live_bytes'], 0)

    def test_reused_slot_alignment_and_nonoverlapping_live_ranges(self):
        backing = np.zeros(512, np.uint8)
        a, b, c = backing[4:36].view(np.float32), backing[8:40].view(np.float64), backing[136:168].view(np.float64)
        calls = (SimpleNamespace(inputs=(a, b), outputs=(), executable=SimpleNamespace(workspace_bytes=32)),
                 SimpleNamespace(inputs=(c,), outputs=(), executable=SimpleNamespace(workspace_bytes=0)))
        _, components, offsets, scratch, size = _layout(calls, reuse_storage=True)
        self.assertLess(size, _layout(calls)[-1])
        for (start, end, members), offset in zip(components, offsets):
            for a in members: self.assertEqual((offset + a.ctypes.data - start) % a.dtype.alignment, 0)
            self.assertLessEqual(offset + end - start, scratch)

    def test_empty_program_tensors_still_order_compute(self):
        graph, _ = self.chain(size=0, budget=0)
        self.assertEqual(graph.storage_lifetimes, ((),))
        run = self.runtime().submit_transfer_graph(graph)
        run.wait(3)
        self.assertEqual(len(run.records), 4)
        for a, b in zip(run.records, run.records[1:]): self.assertIn(a['index'], b['dependencies'])


if __name__ == '__main__': unittest.main()
