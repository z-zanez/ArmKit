import math
import unittest
from types import SimpleNamespace

from aks import ExecutionResources, TensorType, Tile
from aks.candidate_cost import (FEATURE_VERSION, CostEstimate, TargetPerformanceProfile,
                                choose, estimate, extract)
from aks.logical_candidates import generate
from test_fp32_stream_policy import TARGET


class CandidateSpaceTests(unittest.TestCase):
    def test_full_reductions_and_explicit_axes_do_not_depend_on_precision(self):
        specs = dict(rows=Tile('x', 1), depth=Tile('x', 2, 'reduction'))
        resources = ExecutionResources(TARGET, 7, 768 << 10)
        spaces = []
        for dtype in ('f32', 'f16', 'bf16'):
            tensors = dict(x=TensorType((3, 257, 997), dtype))
            rows = generate(specs, tensors, {}, resources)
            spaces.append([row['tiles'] for row in rows])
            self.assertLessEqual(len(rows), 16)
            self.assertEqual(len(rows), len({tuple(r['tiles'].items()) for r in rows}))
            self.assertTrue(any(row['tiles']['depth'] == 997 for row in rows))
            fixed = generate(specs, tensors, dict(rows=19), resources)
            self.assertTrue(all(row['tiles']['rows'] == 19 for row in fixed))
        self.assertEqual(spaces[0], spaces[1])
        self.assertEqual(spaces[1], spaces[2])

    def test_fixed_geometry_is_not_expanded(self):
        rows = generate(dict(rows=Tile('x', 0)), dict(x=TensorType((23, 41))),
                        dict(rows=13), ExecutionResources(TARGET, 3, 768 << 10))
        self.assertEqual([r['tiles'] for r in rows], [dict(rows=13)])


class CostTests(unittest.TestCase):
    def plan(self, stages, *, tasks=7, owners=None):
        return dict(workers=4, physical_grid=[tasks], compute_tasks=tasks,
                    preparation=None if owners is None else dict(domain_axes=[0]),
                    private_cache_bytes=768 << 10, active_worker_workspace_bytes=2 << 20,
                    memory=dict(workspace_bytes=8 << 20),
                    lowered_work=dict(frontier='emission-ir-v1', stages=stages))

    def stage(self, role, operations, invocations=7):
        return dict(role=role, operations=operations, invocations=invocations)

    def profile(self, **rates):
        return TargetPerformanceProfile(dict(feature_version=FEATURE_VERSION,
            context=dict(target='test'), evidence=['synthetic-test-only'],
            ns_per_unit=rates, pairwise_log_error=math.log(1.03)))

    def test_stage_unknown_does_not_erase_known_work(self):
        plan = self.plan([self.stage('prepare', None), self.stage('compute',
                         {'arm_mopa': dict(lower=70, upper=70)})])
        f = extract(plan)
        self.assertEqual(f.demands['compute:matrix_f32'], [20., 20.])
        self.assertTrue(f.unknown)
        cost = estimate(f, self.profile(**{'compute:matrix_f32': 1.,
                                         'launch:waves': 2., 'launch:call': 3.}))
        self.assertEqual(cost.lower_ns, 27.)
        self.assertIsNone(cost.upper_ns)

    def test_reservation_is_not_a_cache_rejection(self):
        plan = self.plan([self.stage('compute', {'arm_mopa_bf16': dict(lower=70, upper=70)})])
        features = extract(plan)
        self.assertFalse(features.storage['allocation_is_cache_footprint'])
        self.assertNotIn('workspace_cache_ratio', features.demands)
        self.assertGreater(features.storage['private_reservation_bytes'], features.storage['private_cache_bytes'])

    def test_common_work_remains_in_complete_call_ratio(self):
        profile = self.profile()
        def cost(ns):
            return CostEstimate(ns, ns, {}, (), profile.digest)
        self.assertEqual(choose({'a': cost(1002), 'b': cost(1001)}, 'a', profile), 'a')
        self.assertEqual(choose({'a': cost(1002), 'b': cost(900)}, 'a', profile), 'b')
        unknown = CostEstimate(1, None, {}, ('memory',), profile.digest)
        self.assertEqual(choose({'a': cost(1002), 'b': unknown}, 'a', profile), 'a')

    def test_missing_rate_is_not_zero(self):
        f = extract(self.plan([self.stage('compute', {'arm_mopa_i8': dict(lower=7, upper=7)})]))
        cost = estimate(f, self.profile(**{'launch:call': 1., 'launch:waves': 1.}))
        self.assertIn('compute:matrix_i8', cost.unknown)
        self.assertIsNone(cost.upper_ns)

    def test_exact_matrix_work_and_uncertain_exports_use_different_decisions(self):
        profile = self.profile()
        profile = TargetPerformanceProfile(profile.data | {'exact_matrix_log_margin': math.log(1.005)})
        anchor = CostEstimate(100, 104, {'compute:matrix_f32': [60, 60],
            'compute:za_read': [20, 20]}, (), profile.digest, 100)
        exact = CostEstimate(99, 103, {'compute:matrix_f32': [60, 60],
            'compute:za_read': [19, 19]}, (), profile.digest, 99)
        bounded = CostEstimate(99, 106, {'compute:matrix_f32': [60, 60],
            'compute:za_read': [16, 22]}, (), profile.digest, 99)
        self.assertEqual(choose({'a': anchor, 'b': exact}, 'a', profile), 'b')
        self.assertEqual(choose({'a': anchor, 'b': bounded}, 'a', profile), 'a')
        noise = CostEstimate(99.9, 103.9, exact.components, (), profile.digest, 99.9)
        self.assertEqual(choose({'a': anchor, 'b': noise}, 'a', profile), 'a')

    def test_invalid_calibration_is_rejected(self):
        with self.assertRaises(ValueError):
            self.profile(**{'compute:matrix_f32': float('nan')})
        with self.assertRaises(ValueError):
            self.profile(**{'compute:matrix_f32': -1.})
        profile = self.profile()
        for margin in (0, -1, float('nan'), float('inf'), 1):
            with self.subTest(margin=margin), self.assertRaises(ValueError):
                TargetPerformanceProfile(profile.data | {'exact_matrix_log_margin': margin})
        TargetPerformanceProfile(profile.data | {'pairwise_log_error': 0})

    def test_calibrated_prediction_keeps_common_work_and_unknowns(self):
        profile = self.profile(**{'compute:matrix_f32': 1., 'launch:waves': 0., 'launch:call': 1000.})
        profile = TargetPerformanceProfile(profile.data | {'bounded_work_fraction': .25})
        a = estimate(extract(self.plan([self.stage('compute',
            {'arm_mopa': dict(lower=7, upper=14)})])), profile)
        b = estimate(extract(self.plan([self.stage('compute',
            {'arm_mopa': dict(lower=7, upper=7)})])), profile)
        self.assertEqual(a.predicted_ns, 1002.5)
        self.assertEqual(choose({'a': a, 'b': b}, 'a', profile), 'a')
        missing = estimate(extract(self.plan([self.stage('compute', None)])), profile)
        self.assertIsNone(missing.predicted_ns)

    def test_offline_profile_matching_never_probes_host(self):
        from unittest.mock import patch
        from aks.performance_profile import for_resources
        profile = self.profile()
        profile = TargetPerformanceProfile(profile.data | {'context': dict(
            backend='llvm', workers=4, cache_bytes=768 << 10,
            compiler=dict(sha256='abc', triple='aarch64', flags=['-O3']))})
        resources = ExecutionResources(TARGET, 4, 768 << 10, (profile,))
        compiler = SimpleNamespace(identity=profile.data['context']['compiler'])
        with patch('aks.target.Target.host', side_effect=AssertionError('host query')):
            self.assertIs(for_resources(resources, 'llvm', compiler), profile)
            self.assertIsNone(for_resources(resources, 'c', compiler))
            self.assertIsNone(for_resources(ExecutionResources(TARGET, 8, 768 << 10, (profile,)), 'llvm', compiler))
            self.assertIsNone(for_resources(resources, 'llvm', SimpleNamespace(identity=dict(sha256='other'))))

    def test_c_panel_calibration_is_scoped_to_matching_resources(self):
        from aks.performance_profile import bundled_profile, for_resources
        profile = bundled_profile('480fd220-c')
        resource = ExecutionResources(TARGET, 32, 768 << 10, (profile,))
        compiler = SimpleNamespace(identity=profile.data['context']['compiler'])
        self.assertIsNone(for_resources(resource, 'c', compiler))
        self.assertIs(for_resources(resource, 'c', compiler, include_panel_only=True), profile)
        self.assertIsNone(for_resources(resource, 'llvm', compiler, include_panel_only=True))


class StorageTests(unittest.TestCase):
    def test_only_accessed_slots_enter_windows(self):
        from aks.candidate_storage import access_windows
        from aks.lowering import Instruction, Value
        address, predicate = Value('address', 'i64'), Value('predicate', 'vpred')
        body = [Instruction('arm_stream', body=[
            Instruction('arm_workspace_load', Value('value', 'vf32'), (predicate, address)),
            Instruction('arm_mopa')])]
        program = SimpleNamespace(allocations=((0, 64, False), (64, 4096, True)),
            workspace_references=(('address', 0, 4, 0),), workspace_bytes=4160,
            setup=[], body=body)
        report = access_windows(program)
        self.assertEqual(report['accessed_bytes'], 64)
        self.assertEqual(report['unresolved_accesses'], 0)
        self.assertEqual(report['regions'][0]['accessed_bytes'], 64)
        self.assertTrue(report['regions'][0]['contains_matrix'])
        self.assertFalse(report['actual_cache_traffic'])

    def test_aliases_are_unioned_and_unknown_addresses_remain_visible(self):
        from aks.candidate_storage import access_windows, union_bytes
        from aks.lowering import Instruction, Value
        self.assertEqual(union_bytes([(0, 128), (64, 192)]), 192)
        program = SimpleNamespace(allocations=((0, 64, False),), workspace_references=(),
            workspace_bytes=64, setup=[], body=[Instruction('workspace_load',
            Value('value', 'i64'), (Value('external', 'i64'),))])
        self.assertEqual(access_windows(program)['unresolved_accesses'], 1)


if __name__ == '__main__':
    unittest.main()
