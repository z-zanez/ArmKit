import unittest
from unittest.mock import patch

import numpy as np

from aks import PreparedTransferGraph
import test_transfer_graph as graph_tests


class PreparedGraphHazardTests(unittest.TestCase):
    setUp = graph_tests.TransferGraphTests.setUp
    executable = graph_tests.TransferGraphTests.executable
    runtime = graph_tests.TransferGraphTests.runtime
    blocker = graph_tests.TransferGraphTests.blocker
    chain = graph_tests.TransferGraphTests.chain

    def test_replays_do_not_rescan_internal_conflicts(self):
        graph, arrays = self.chain(length=8)
        runtime = self.runtime(max_pending=64)
        with patch.object(runtime, '_conflict', side_effect=AssertionError('internal hazard rescan')):
            for _ in range(3):
                arrays[0] += 1
                runtime.submit_transfer_graph(graph).wait(3)
                np.testing.assert_array_equal(arrays[-1], arrays[0] * 256)

    def test_cached_dependencies_match_dynamic_reference(self):
        rng = np.random.default_rng(282609)
        for reuse in (False, True):
            for trial in range(16):
                base = rng.integers(-2, 3, 64).astype(np.float32)
                expected = base.copy()
                calls = []
                for _ in range(8):
                    left, right = rng.integers(0, 15, 2) * 4
                    calls.append(self.executable(4).prepare(x=base[left:left + 4], outputs=(base[right:right + 4],)))
                    expected[right:right + 4] = expected[left:left + 4] * 2
                graph = PreparedTransferGraph(calls, self.pool, max_staging_bytes=4096, reuse_storage=reuse)
                runtime = self.runtime(max_pending=64)
                # The old submission algorithm independently recomputes hazards.
                original = runtime._submit_requests
                def dynamic(requests, prepare_result=None, **kwargs):
                    return original(requests, prepare_result)
                seed = base.copy()
                with patch.object(runtime, '_submit_requests', side_effect=dynamic):
                    reference = runtime.submit_transfer_graph(graph)
                    reference.wait(3)
                np.testing.assert_array_equal(base, expected)
                base[:] = seed
                actual = runtime.submit_transfer_graph(graph)
                actual.wait(3)
                np.testing.assert_array_equal(base, expected)
                def normalized(run):
                    first = run.records[0]['index']
                    return [sorted(i - first for i in row['dependencies']) for row in run.records]
                self.assertEqual(normalized(actual), normalized(reference), (reuse, trial))
                runtime.close()

    def test_staged_metadata_change_rejected_before_submission(self):
        for select in (lambda s: s.source, lambda s: s.destination,
                       lambda s: s.call.inputs[0], lambda s: s.call.outputs[0], lambda s: s.call.workspace):
            graph, _ = self.chain()
            # Try each selector on its applicable step kind.
            for step in graph._steps:
                try:
                    array = select(step)
                    if array is not None: break
                except AttributeError:
                    continue
            previous = array.flags.writeable
            array.flags.writeable = not previous
            runtime = self.runtime()
            with self.assertRaisesRegex(ValueError, 'metadata'):
                runtime.submit_transfer_graph(graph)
            self.assertEqual((runtime._index, graph._events), (0, ()))
            array.flags.writeable = previous

    def test_external_pending_hazards_still_checked(self):
        graph, arrays = self.chain()
        runtime = self.runtime(max_pending=64)
        gate, release = self.blocker(runtime)
        source = np.full_like(arrays[0], 7)
        upload = runtime.copy(source, arrays[0], after=(gate,))
        with patch.object(runtime, '_conflict', wraps=runtime._conflict) as conflict:
            run = runtime.submit_transfer_graph(graph)
            self.assertGreater(conflict.call_count, 0)
        self.assertIn(upload.record['index'], run.records[0]['dependencies'])
        release.set()
        run.wait(3)
        np.testing.assert_array_equal(arrays[-1], 28)

    def test_malformed_cached_edges_are_atomic(self):
        graph, arrays = self.chain()
        runtime = self.runtime()
        for invalid in ((), ((99,),) + graph._hazards[1:], ((True,),) + graph._hazards[1:]):
            with patch.object(graph, '_hazards', invalid):
                with self.assertRaises(ValueError): runtime.submit_transfer_graph(graph)
            self.assertEqual((runtime._index, graph._events), (0, ()))
        runtime.submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(arrays[-1], arrays[0] * 4)


if __name__ == '__main__':
    unittest.main()
