import gc
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import AsyncExecutionError, PreparedTransferGraph
from aks.async_runtime import _Operation
from aks.runtime import PreparedCall
from aks.transfer_graph import _MetadataCheck
import test_transfer_graph as fixtures


class TransferGraphCheckTests(unittest.TestCase):
    setUp = fixtures.TransferGraphTests.setUp
    executable = fixtures.TransferGraphTests.executable
    runtime = fixtures.TransferGraphTests.runtime
    blocker = fixtures.TransferGraphTests.blocker
    chain = fixtures.TransferGraphTests.chain

    def native_graph(self, *, reuse=False):
        graph, arrays = self.chain()
        def guard(context, buffers):
            return _MetadataCheck(tuple((a, PreparedCall._signature(a)) for a in buffers))
        with patch('aks.buffer_guard._require_runtime'), patch('aks.buffer_guard.prepare_native_guard', side_effect=guard):
            result = PreparedTransferGraph(graph.original_calls, self.pool, max_staging_bytes=4096,
                reuse_storage=reuse, buffer_checks='native', binding_context=object())
        return result, arrays

    def test_descriptor_creation_never_recaptures_graph_metadata(self):
        graph, arrays = self.chain(length=8)
        runtime = self.runtime(max_pending=64)
        original = _Operation.__init__
        def initialize(instance, *args, **kwargs):
            with patch.object(PreparedCall, '_signature', side_effect=AssertionError('recaptured at submission')):
                original(instance, *args, **kwargs)
            self.assertEqual(instance.signatures, ())
            self.assertTrue(any(instance._validation is check for check in graph._operation_checks))
        with patch.object(_Operation, '__init__', initialize):
            for _ in range(3):
                arrays[0] += 1
                runtime.submit_transfer_graph(graph).wait(3)
                np.testing.assert_array_equal(arrays[-1], arrays[0] * 256)

    def test_native_guard_is_used_for_submit_and_worker_checks(self):
        graph, _ = self.native_graph()
        with patch.object(graph, '_metadata_guard') as guard, \
                patch.object(PreparedCall, '_signature', side_effect=AssertionError('Python snapshot')):
            graph._validate()
            guard.assert_called_once_with()
        self.assertTrue(all(check is graph._metadata_guard for check in graph._operation_checks))
        self.assertEqual(graph.buffer_checks, 'native')
        with self.assertRaises(AttributeError): graph.buffer_checks = 'python'

    def test_python_checks_cover_public_and_each_operation_view(self):
        graph, _ = self.chain()
        for step, check in zip(graph._steps, graph._operation_checks):
            arrays = ((*step.call.inputs, *step.call.outputs, step.call.workspace) if step.call is not None
                      else (step.source, step.destination))
            checked = {id(a) for a, _ in check.guards}
            self.assertTrue({id(a) for a, _ in graph._guards} <= checked)
            self.assertTrue({id(a) for a in arrays} <= checked)
            self.assertEqual(len(checked), len(check.guards))

    def test_native_mutation_rejected_before_publication(self):
        for staged in (False, True):
            graph, arrays = self.native_graph()
            target = graph._hazard_guards[0][0] if staged else arrays[0]
            target.flags.writeable = False
            runtime = self.runtime()
            with self.assertRaisesRegex(ValueError, 'metadata'): runtime.submit_transfer_graph(graph)
            self.assertEqual((runtime._index, graph._events), (0, ()))

    def test_queued_native_mutation_fails_without_copy(self):
        for staged in (False, True):
            graph, arrays = self.native_graph()
            runtime = self.runtime()
            gate, release = self.blocker(runtime)
            run = runtime.submit_transfer_graph(graph, after=(gate,))
            target = graph._hazard_guards[0][0] if staged else arrays[0]
            target.flags.writeable = False
            release.set()
            with self.assertRaisesRegex(AsyncExecutionError, 'metadata'): run.wait(3)
            for array in arrays[1:]: np.testing.assert_array_equal(array, -1)

    def test_native_reuse_lifetime_and_cancellation(self):
        graph, arrays = self.native_graph(reuse=True)
        runtime = self.runtime()
        runtime.submit_transfer_graph(graph).wait(3)
        np.testing.assert_array_equal(arrays[-1], arrays[0] * 4)
        gate, release = self.blocker(runtime)
        run = runtime.submit_transfer_graph(graph, after=(gate,))
        refs = [weakref.ref(a) for a in arrays]
        del graph, arrays
        gc.collect()
        self.assertTrue(all(r() is not None for r in refs))
        self.assertGreater(self.pool.stats['live_bytes'], 0)
        run.cancel()
        release.set()
        with self.assertRaises(AsyncExecutionError): run.wait(3)
        gc.collect()
        self.assertTrue(all(r() is None for r in refs))
        self.assertEqual(self.pool.stats['live_bytes'], 0)

    def test_invalid_options_precede_allocation(self):
        graph, _ = self.chain()
        with patch.object(self.pool, 'zeros', side_effect=AssertionError('allocated')):
            for kwargs in (dict(buffer_checks='unchecked'), dict(binding_context=object())):
                with self.assertRaises(ValueError):
                    PreparedTransferGraph(graph.original_calls, self.pool, max_staging_bytes=4096, **kwargs)
            with patch('aks.buffer_guard.platform.system', return_value='Linux'):
                with self.assertRaisesRegex(ValueError, 'compiler'):
                    PreparedTransferGraph(graph.original_calls, self.pool, max_staging_bytes=4096, buffer_checks='native')


if __name__ == '__main__': unittest.main()
