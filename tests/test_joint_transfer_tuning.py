"""Joint scheduling/placement semantics; synthetic clocks are not performance."""
import gc
import unittest
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, TransferCandidate, TransferTuningError,
                 tune_transfer_candidates)
from aks.placement_policy import _validate_report
import test_placement_tuning as placement_tests
import test_transfer as transfer_tests


class JointTransferTuningTests(unittest.TestCase):
    runtime = transfer_tests.TransferTests.runtime
    blocker = transfer_tests.TransferTests.blocker

    def setUp(self):
        placement_tests.PlacementTuningTests.setUp(self)
        self.other = transfer_tests.TransferTests.executable(self)
        self.other.library = self.exe.library
        self.other.metadata = {'test_only': 'reference-execution', 'schedule': 'alternative'}
        self.other.workspace_bytes = 8192
        self.scratch = np.empty(8192, np.uint8)
        self.seen = []
        original = self.other.prepare_transfer
        def prepare(*args, **kwargs):
            plan = original(*args, **kwargs)
            self.duration = 300 if plan.placement == self.direct else 50
            self.seen.append(plan.placement)
            return plan
        prepare_patch = patch.object(self.other, 'prepare_transfer', side_effect=prepare)
        self.other_prepare = prepare_patch.start()
        self.addCleanup(prepare_patch.stop)
        self.candidates = tuple(TransferCandidate(e, p) for e in (self.exe, self.other)
                                for p in (self.direct, self.staged))

    def tune(self, **kw):
        args = dict(runtime=self.async_runtime, memory_pool=self.pool, outputs=(self.out,),
                    reference=(self.ref,), rtol=0, atol=0, environment={'buffers': 'test-mocked'},
                    workspace=self.scratch, rounds=4, repetitions=2, warmups=0)
        args.update(kw)
        candidates = args.pop('candidates', self.candidates)
        return tune_transfer_candidates(candidates, {'x': self.x}, **args)

    def test_joint_winner_can_differ_from_direct_schedule_winner(self):
        with patch('aks.runtime.Compiler.build', side_effect=AssertionError('no compilation')):
            result = self.tune()
        self.assertIs(result.executable, self.other)
        self.assertEqual(result.placement, self.staged)
        report = result.report
        self.assertEqual(report['schema'], 'aks-joint-transfer-tuning-v1')
        self.assertEqual(report['selected_index'], 3)
        self.assertEqual([r['median_ns'] for r in report['candidates']], [200, 100, 300, 50])
        self.assertEqual([r['executable_index'] for r in report['candidates']], [0, 0, 1, 1])
        self.assertEqual([r['pool_bytes'] for r in report['candidates']], [0, 8192, 0, 16384])
        self.assertEqual(len(report['contexts']), 2)
        with patch.object(self.pool, 'zeros', side_effect=AssertionError('replay allocation')):
            self.x += 3
            result.submit().wait(3)
        np.testing.assert_array_equal(self.out, self.x * 2)
        report['selected_index'] = -1
        self.assertEqual(result.report['selected_index'], 3)
        # Joint reports must never be interpreted by the single-executable cache.
        with self.assertRaisesRegex(ValueError, 'schema v2'): _validate_report(result.report)

    def test_candidate_specific_workspace_capacity_and_release(self):
        result = self.tune(pool_limit=8192)
        self.assertEqual(result.report['candidates'][3]['status'], 'memory-skipped')
        self.assertIs(result.executable, self.exe)
        self.assertEqual(result.placement, self.staged)
        del result
        gc.collect()
        self.assertEqual(self.pool.stats['live_bytes'], 0)

    def test_confirmation_reference_can_be_from_another_schedule(self):
        result = self.tune(policy=ConfirmationPolicy(2, rounds=32))
        self.assertEqual(result.report['selected_index'], 3)
        self.assertTrue(result.report['confirmation']['summary']['accepted'])
        self.assertEqual(len(result.report['confirmation']['visits']), 64)
        del result
        result = self.tune(policy=ConfirmationPolicy(2, min_speedup=10, rounds=32))
        self.assertEqual(result.report['selected_index'], 2)
        self.assertFalse(result.report['confirmation']['summary']['accepted'])

    def test_bad_second_schedule_rejected_without_output_mutation(self):
        invalid = transfer_tests.TransferTests.executable(self, size=9)
        self.out.fill(11)
        with self.assertRaisesRegex(ValueError, 'same specialized kernel'):
            self.tune(candidates=(self.candidates[0], TransferCandidate(invalid, self.direct)))
        np.testing.assert_array_equal(self.out, 11)
        self.assertFalse(self.prepare_mock.called)
        with self.assertRaisesRegex(ValueError, 'workspace is too small'):
            self.tune(workspace=np.empty(0, np.uint8))
        np.testing.assert_array_equal(self.out, 11)
        self.assertFalse(self.prepare_mock.called)

    def test_duplicate_binary_contract_rejected_before_search(self):
        for candidates in ((self.candidates[0], self.candidates[0]),):
            with self.assertRaisesRegex(ValueError, 'duplicate executable'):
                self.tune(candidates=candidates)
        self.other.metadata = self.exe.metadata
        self.other.workspace_bytes = self.exe.workspace_bytes
        with self.assertRaisesRegex(ValueError, 'duplicate executable'):
            self.tune(candidates=(self.candidates[0], self.candidates[2]))
        self.assertFalse(self.prepare_mock.called)

    def test_wrong_result_is_excluded_across_all_placements(self):
        with patch.object(self.other, '_call', return_value=0):
            result = self.tune()
        self.assertEqual(result.report['selected_index'], 1)
        self.assertEqual([r['status'] for r in result.report['candidates'][2:]],
                         ['incorrect', 'incorrect'])

    def test_runtime_failure_stops_joint_search(self):
        with patch.object(self.other, '_call', side_effect=RuntimeError('candidate fault')):
            with self.assertRaises(TransferTuningError) as caught: self.tune()
        report = caught.exception.report
        self.assertEqual(report['candidates'][2]['status'], 'failed')
        self.assertEqual(report['candidates'][3]['status'], 'pending')
        self.assertIsNone(report['selected_index'])

    def test_unselected_context_mutation_prevents_selection(self):
        original = self.other_prepare.side_effect
        def prepare(*args, **kwargs):
            plan = original(*args, **kwargs)
            self.exe.metadata['changed'] = True
            return plan
        self.other_prepare.side_effect = prepare
        with self.assertRaises(TransferTuningError) as caught: self.tune()
        self.assertEqual(caught.exception.report['candidates'][3]['status'], 'failed-finalization')
        self.assertIn('context changed', caught.exception.report['candidates'][3]['reason'])

    def test_global_budget_and_balanced_order(self):
        result = self.tune(max_candidates=3)
        self.assertEqual(result.report['candidates'][3]['status'], 'budget-skipped')
        self.assertEqual(result.report['selected_index'], 1)
        del result
        with self.assertRaises(ValueError): self.tune(max_candidates=3, policy=ConfirmationPolicy(3))
        self.prepared.clear()
        self.seen.clear()
        result = self.tune()
        self.assertEqual(len(self.prepared), 10)
        self.assertEqual(len(self.seen), 11)
        self.assertEqual(result.report['common_rounds'], 4)
        self.assertEqual([len(r['samples_ns']) for r in result.report['candidates']], [4] * 4)

    def test_iterable_buffers_are_materialized_once(self):
        result = self.tune(outputs=iter((self.out,)), reference=iter((self.ref,)))
        self.assertEqual(result.report['selected_index'], 3)
        del result
        result = self.tune(outputs=None)
        result.submit().wait(3)
        np.testing.assert_array_equal(result.plan.outputs[0], self.ref)

    def test_invalid_candidates_and_options(self):
        for candidates in ((), (object(),)):
            with self.assertRaises(TypeError): self.tune(candidates=candidates)
        for options in (dict(rounds=1), dict(max_candidates=True), dict(policy=object()),
                        dict(rtol=float('nan')), dict(pool_limit=-1)):
            with self.subTest(options=options), self.assertRaises((TypeError, ValueError)):
                self.tune(**options)
        self.assertFalse(self.prepare_mock.called)


if __name__ == '__main__': unittest.main()
