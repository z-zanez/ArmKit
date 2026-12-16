import copy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import ConfirmationPolicy, TuningDatabase, load_tuning_report, tune_cached
from aks.tuning import _json
from aks.tuning_selection import confirmation_order, confirmation_summary
import test_tuning as tuning_tests


class ConfirmationStatisticsTests(unittest.TestCase):
    def test_strong_effect_passes_and_small_effect_does_not(self):
        policy = ConfirmationPolicy(0, rounds=32)
        strong = confirmation_summary([120.] * 32, [100.] * 32, policy)
        self.assertTrue(strong['accepted'])
        self.assertEqual(strong['sign_tail'], 1 / 256)
        self.assertFalse(confirmation_summary([102.] * 32, [100.] * 32, policy)['accepted'])

    def test_order_noise_and_budget_are_not_hidden(self):
        policy = ConfirmationPolicy(0, rounds=32)
        self.assertEqual([confirmation_order(i) for i in range(4)],
            [['reference', 'candidate'], ['candidate', 'reference'],
             ['candidate', 'reference'], ['reference', 'candidate']])
        reference = [v for value in (120., 90.) * 4 for v in [value] * 4]
        result = confirmation_summary(reference, [100.] * 32, policy)
        self.assertEqual(result['wins'], 4)
        self.assertFalse(result['accepted'])
        partial = confirmation_summary([200.] * 31, [100.] * 31, policy)
        self.assertEqual(partial['blocks'], 7)
        self.assertFalse(partial['complete'])
        self.assertFalse(partial['accepted'])

    def test_invalid_policies_and_samples(self):
        for options in ({'reference_index': True}, {'rounds': 31}, {'rounds': 36.},
                        {'rounds': 5000}, {'alpha': 0}, {'alpha': .5}, {'alpha': True},
                        {'min_speedup': .99}, {'min_speedup': float('nan')}):
            with self.assertRaises(ValueError): ConfirmationPolicy(**({'reference_index': 0} | options))
        policy = ConfirmationPolicy(0, rounds=32)
        for reference, candidate in (([1], []), ([0], [1]), ([float('inf')], [1]),
                                      ([True], [1]), ([1] * 33, [1] * 33)):
            with self.assertRaises(ValueError): confirmation_summary(reference, candidate, policy)


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = tuning_tests.TuningTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.policy = ConfirmationPolicy(0, rounds=32)

    def test_new_measurements_confirm_search_proposal(self):
        result = self.fixture.run_tune(policy=self.policy)
        self.assertEqual(result.report['schema'], 2)
        self.assertEqual(result.report['selected'], 2)
        confirm = result.report['confirmation']
        self.assertEqual(confirm['status'], 'complete')
        self.assertTrue(confirm['summary']['accepted'])
        self.assertEqual(confirm['samples_ns']['reference'], [3200.] * 32)
        self.assertEqual(confirm['samples_ns']['candidate'], [1600.] * 32)
        self.assertEqual(confirm['order'], [confirmation_order(i) for i in range(32)])

    def test_minimum_effect_retains_reference_and_proposal_evidence(self):
        result = self.fixture.run_tune(policy=ConfirmationPolicy(0, min_speedup=2.1, rounds=32))
        self.assertEqual(result.report['selected'], 0)
        self.assertEqual(result.report['confirmation']['candidate_index'], 2)
        self.assertFalse(result.report['confirmation']['summary']['accepted'])
        np.testing.assert_array_equal(result.call()[0], self.fixture.x * 2)

    def test_reference_is_prepared_first_and_not_retested_against_itself(self):
        result = self.fixture.run_tune(policy=ConfirmationPolicy(2, rounds=32))
        self.assertEqual(self.fixture.builds[0], self.fixture.configs[2].schedule)
        self.assertEqual(result.report['selected'], 2)
        self.assertEqual(result.report['confirmation']['status'], 'same-as-reference')
        self.assertEqual(result.report['confirmation']['order'], [])

    def test_reference_must_be_legal_and_within_budgets(self):
        with self.assertRaises(ValueError): self.fixture.run_tune(policy=ConfirmationPolicy(3))
        with self.assertRaises(ValueError): self.fixture.run_tune(policy=ConfirmationPolicy(2), max_candidates=2)
        self.assertFalse(self.fixture.builds)
        self.fixture.unsupported = {32}
        with self.assertRaisesRegex(RuntimeError, 'reference could not'): self.fixture.run_tune(policy=self.policy)

    def test_confirmation_budget_exhaustion_retains_reference(self):
        # Fixture clocks advance on calls. Search takes < 0.3 s; confirmation
        # exceeds this bound under the scaled clock, after complete paired rounds.
        with patch('aks.tuning.time.perf_counter', side_effect=lambda: self.fixture.clock / 1e6):
            result = self.fixture.run_tune(policy=self.policy, max_seconds=.4)
        confirm = result.report['confirmation']
        self.assertEqual(confirm['status'], 'budget-exhausted')
        self.assertLess(len(confirm['order']), 32)
        self.assertEqual(result.report['selected'], 0)
        self.assertFalse(confirm['summary']['accepted'])

    def test_numerical_error_during_confirmation_is_not_a_fallback(self):
        self.fixture.fail_after = 70
        with self.assertRaises(AssertionError): self.fixture.run_tune(policy=self.policy)

    def test_report_recomputes_confirmation_decision(self):
        result = self.fixture.run_tune(policy=self.policy)
        path = Path(self.fixture.temp.name) / 'confirmation.json'
        result.save(path)
        self.assertEqual(load_tuning_report(path), result.report)
        for kind in ('order', 'summary', 'proposal', 'selected'):
            report = copy.deepcopy(result.report)
            if kind == 'order': report['confirmation']['order'][0].reverse()
            elif kind == 'summary': report['confirmation']['summary']['accepted'] = False
            elif kind == 'proposal': report['confirmation']['candidate_index'] = 1
            else: report['selected'] = 0
            path.write_text(json.dumps({'report': report, 'sha256': hashlib.sha256(_json(report).encode()).hexdigest()}))
            with self.assertRaises(ValueError): load_tuning_report(path)

    def test_cached_policy_is_part_of_identity_and_preserves_fallback(self):
        f = self.fixture
        database = TuningDatabase(Path(f.temp.name) / 'confirmed.sqlite3')
        def cached(policy):
            return tune_cached(f.kernel, {'x': f.x}, f.configs, database=database,
                compiler=f.compiler, target=f.target, reference=(f.x * 2,), rtol=0, atol=0,
                environment={'memory': 'test-stub'}, policy=policy, rounds=6, repetitions=3)
        baseline = cached(ConfirmationPolicy(0, min_speedup=2.1, rounds=32))
        with patch('aks.tuning_database.tune', side_effect=AssertionError('unexpected search')):
            restored = cached(ConfirmationPolicy(0, min_speedup=2.1, rounds=32))
        self.assertTrue(restored.reused)
        self.assertEqual(restored.configuration, f.configs[0])
        changed = cached(self.policy)
        self.assertNotEqual(baseline.cache_key, changed.cache_key)
        self.assertEqual(changed.configuration, f.configs[2])


if __name__ == '__main__': unittest.main()
