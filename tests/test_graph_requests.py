import gc
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks.async_runtime import AsyncRuntime, _Request
import test_transfer_graph as fixtures
import test_managed_launch as managed


class PreparedGraphRequestTests(unittest.TestCase):
    checks, dispatch = 'python', 'ctypes'
    setUp = fixtures.TransferGraphTests.setUp
    executable = fixtures.TransferGraphTests.executable
    runtime = fixtures.TransferGraphTests.runtime
    blocker = fixtures.TransferGraphTests.blocker
    chain = fixtures.TransferGraphTests.chain

    def test_replay_reuses_descriptors_without_construction(self):
        graph, arrays = self.chain(length=8)
        runtime = self.runtime(max_pending=64)
        requests = graph._requests
        with patch.object(_Request, '__init__', side_effect=AssertionError('request reconstructed')), \
                patch.object(runtime, '_copy_request', side_effect=AssertionError('copy reconstructed')), \
                patch.object(runtime, '_describe_compute', side_effect=AssertionError('compute reconstructed')):
            previous = ()
            for _ in range(3):
                arrays[0] += 1
                run = runtime.submit_transfer_graph(graph)
                run.wait(3)
                self.assertIs(graph._requests, requests)
                self.assertTrue(all(r.after == () for r in requests))
                self.assertFalse(set(previous) & set(run.events))
                previous = run.events
                np.testing.assert_array_equal(arrays[-1], arrays[0] * 256)

    def test_each_request_retains_labels_guards_and_parents(self):
        graph, _ = self.chain()
        for request, step, guard in zip(graph._requests, graph._steps, graph._operation_checks):
            self.assertIs(request.validation, guard)
            self.assertEqual(request.parents, step.parents)
            self.assertIs(request.call, step.call)
            self.assertEqual(request.lane, 'copy' if step.call is None else 'compute')
            self.assertEqual(request.after, ())

    def test_common_after_applies_to_all_operations_without_retention(self):
        graph, arrays = self.chain()
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        run = runtime.submit_transfer_graph(graph, after=(e for e in (gate,)))
        for record in run.records:
            self.assertIn(gate.record['index'], record['dependencies'])
        self.assertTrue(all(r.after == () for r in graph._requests))
        np.testing.assert_array_equal(arrays[-1], -1)
        release.set()
        run.wait(3)
        np.testing.assert_array_equal(arrays[-1], arrays[0] * 4)

    def test_foreign_or_invalid_dependency_has_no_partial_publication(self):
        graph, arrays = self.chain()
        runtime = self.runtime()
        foreign = self.runtime().copy(np.zeros(1), np.empty(1))
        foreign.wait(3)
        for after in ((foreign,), (0,)):
            with self.assertRaisesRegex(ValueError, 'dependencies'):
                runtime.submit_transfer_graph(graph, after=after)
            self.assertEqual((runtime._index, graph._events), (0, ()))
        with patch.object(graph, '_requests', graph._requests[:-1]):
            with self.assertRaisesRegex(ValueError, 'coverage'): runtime.submit_transfer_graph(graph)
        np.testing.assert_array_equal(arrays[-1], -1)

    def test_runtime_resources_rechecked_and_changed_cpu_order_rejected(self):
        graph, arrays = self.chain()
        runtime = self.runtime()
        pool = SimpleNamespace(cpus=(2, 3))
        with patch.object(graph, '_request_pools', ((pool, pool.cpus),)):
            for cpus, message in (((2, 9), 'budget'), ((1, 2), 'overlap'), ((3, 2), 'configuration changed')):
                pool.cpus = cpus
                with self.assertRaisesRegex(ValueError, message): runtime.submit_transfer_graph(graph)
                self.assertEqual((runtime._index, graph._events), (0, ()))
            pool.cpus = (2, 3)
            runtime.submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(arrays[-1], arrays[0] * 4)

    def test_compute_descriptor_uses_bound_pool_and_caller_cpu(self):
        pool, _, launch = managed.ManagedLaunchTests.fixture(self)
        pool.cpus = (2, 3)
        launch.executable.pool = object()
        launch._policy = 'caller'
        check = lambda: None
        request, owner = AsyncRuntime._describe_compute(launch, parents=(0,), validation=check)
        self.assertIs(owner, pool)
        self.assertEqual(request.caller_cpu, 2)
        self.assertIs(request.validation, check)
        self.assertEqual(request.parents, (0,))
        self.assertIs(request.reads[0], launch.inputs[0])
        self.assertIs(request.writes[-1], launch.workspace)

    def test_completed_graph_can_move_to_another_runtime(self):
        graph, arrays = self.chain()
        first = AsyncRuntime(copy_cpu=0, compute_cpu=1)
        try:
            first.submit_transfer_graph(graph).wait(3)
        finally:
            first.close()
        reference = weakref.ref(first)
        del first
        gc.collect()
        self.assertIsNone(reference())
        arrays[0] += 1
        self.runtime().submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(arrays[-1], arrays[0] * 4)

    def test_graph_drop_releases_descriptor_buffers_after_completion(self):
        graph, arrays = self.chain()
        runtime = self.runtime()
        gate, release = self.blocker(runtime)
        run = runtime.submit_transfer_graph(graph, after=(gate,))
        refs = [weakref.ref(a) for a in arrays]
        del graph, arrays
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        release.set()
        run.wait(3)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual(self.pool.stats['live_bytes'], 0)


if __name__ == '__main__': unittest.main()
