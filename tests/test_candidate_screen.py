import math
import unittest
from types import SimpleNamespace

from aks.candidate_cost import (CandidateFeatures, CostEstimate, TargetPerformanceProfile,
                                FEATURE_VERSION, choose, estimate, execution_path)
from aks.candidate_screen import metrics, shortlist, REFINEMENT_LIMIT
from aks import TensorType, Tile


class ScreeningTests(unittest.TestCase):
    def row(self, index, work, capacity, trips, status='profiled'):
        return dict(index=index, work_score=work, matrix_live_capacity=capacity,
                    reduction_trips=trips, status=status)

    def test_work_and_capacity_tradeoff_retains_anchor(self):
        records = [self.row(0, 100, 40, (3,)), self.row(1, 20, 80, (1,)),
                   self.row(2, 30, 30, (1,)), self.row(3, 40, 10, (8,))]
        self.assertEqual(shortlist(records), [0, 1, 2])
        self.assertLessEqual(len(shortlist(records)), REFINEMENT_LIMIT)

    def test_unknown_anchor_and_unknown_alternatives(self):
        records = [self.row(0, 100, 40, (), 'unknown'), self.row(1, 20, 80, ())]
        self.assertEqual(shortlist(records), [0])
        records[0]['status'] = 'profiled'
        records[1]['status'] = 'unknown'
        self.assertEqual(shortlist(records), [0])

    def test_dedup_and_deterministic_ties(self):
        records = [self.row(0, 10, 10, (1,)), self.row(1, 10, 10, (1,))]
        self.assertEqual(shortlist(records), [0])

    def test_reduction_diversity_survives_expensive_source_reads(self):
        records = [self.row(0, 100, 40, (5,)), self.row(1, 90, 30, (8,)),
                   self.row(2, 250, 80, (1,)), self.row(3, 180, 100, (1,))]
        self.assertEqual(shortlist(records), [0, 1, 2])

    def test_tail_padding_and_mixed_storage_width(self):
        resources = SimpleNamespace(target=SimpleNamespace(sme_bits=512))
        specs = dict(rows=Tile('x', 0), depth=Tile('x', 1, 'reduction'))
        tensors = dict(x=TensorType((19, 33)))
        base = dict(counts=dict(matrix_fmas=19 * 17 * 33), visited_nodes=3,
                    reduction_volume='input-elements-v1')
        costs = []
        for dtype in ('f32', 'bf16'):
            work = dict(base, matrices=[dict(shape=(19, 17, 33), invocations=1, dtype=dtype)])
            costs.append(metrics(work, specs, tensors, dict(rows=19, depth=17), resources))
        self.assertEqual(costs[0]['reduction_trips'], (2,))
        self.assertEqual(costs[0]['work_score'], 32 * 32 * 33 * 4)
        self.assertEqual(costs[1]['work_score'], 32 * 32 * 34 * 2)
        self.assertGreater(costs[0]['matrix_live_capacity'], costs[1]['matrix_live_capacity'])


class CalibrationDomainTests(unittest.TestCase):
    def profile(self):
        return TargetPerformanceProfile(dict(feature_version=FEATURE_VERSION,
            context={'test': True}, evidence=['synthetic-only'], pairwise_log_error=math.log(1.05),
            ns_per_unit={'compute:matrix_f32': 1.}, coverage=dict(execution_paths=[dict(
                matrix_kinds=['matrix_f32'], stage_roles=['compute'], owner_prepared=False)])))

    def test_execution_path_is_not_matrix_expression_count(self):
        features = CandidateFeatures((dict(role='compute'),), {'compute:matrix_f32': [10, 10]}, (),
            dict(cache_windows=[], source_matrix_expressions=7))
        self.assertEqual(execution_path(features)['matrix_kinds'], ['matrix_f32'])
        self.assertIsNotNone(estimate(features, self.profile()).upper_ns)
        mixed = CandidateFeatures(features.stages, features.demands | {'compute:matrix_bf16': [2, 2]},
                                  (), features.storage)
        self.assertIn('coverage:execution-path', estimate(mixed, self.profile()).unknown)

    def test_costs_from_different_profiles_cannot_be_compared(self):
        profile = self.profile()
        anchor = CostEstimate(100, 100, {}, (), profile.digest, 100)
        other = CostEstimate(1, 1, {}, (), 'different-profile', 1)
        self.assertEqual(choose({'a': anchor, 'b': other}, 'a', profile), 'a')
        self.assertEqual(choose({'a': other, 'b': anchor}, 'a', profile), 'a')

    def test_saved_cost_schema_remains_compatible(self):
        profile = self.profile()
        cost = CostEstimate(100, 100, {}, (), profile.digest, 100)
        self.assertEqual(set(cost.to_dict()), {'lower_ns', 'upper_ns', 'components', 'unknown',
            'profile_digest', 'evidence', 'formal_time_bounds', 'predicted_ns'})


if __name__ == '__main__':
    unittest.main()
