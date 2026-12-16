"""Whole-expression tuning contracts; portable callbacks are not performance evidence."""

from dataclasses import replace
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (Kernel, Schedule, TuningConfig, TuningDatabase, input_tensor, nn,
                 plan_composition, plan_schedules, tune, tune_auto, tune_cached,
                 restore_tuning, load_tuning_report)
from aks.composition import ExpressionPartition, PreparedComposition
from aks.tuning import _inspect_candidate, _validate_report, schedule_candidates
from aks.tuning_database import _report_key
from aks.tuning_resources import PreflightPolicy
from test_auto_schedule import TARGET, offline_compiler
from test_composition import samples
import test_group


def expression(m=3, n=7, k=5):
    a, b = input_tensor('a', (m, k)), input_tensor('b', (k, n))
    return Kernel('partition_softmax', nn.softmax((a @ b) * .125))


def configurations(kernel, backend='llvm'):
    from aks.transforms import common_subexpressions
    cuts = tuple(i for i, n in enumerate(common_subexpressions(kernel).nodes) if n.op == 'matmul')
    matrix = Schedule(matrix_engine='sme', tile=(16, 32, 32), output_layout='strided')
    vector = Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided', workspace_reuse=True)
    return (TuningConfig(matrix, backend, ExpressionPartition(vector, cuts)),
            TuningConfig(matrix, backend),
            TuningConfig(matrix, backend, ExpressionPartition(vector)))


def native_confirmation():
    from aks.tuning_selection import ConfirmationPolicy
    return ConfirmationPolicy(reference_index=0, rounds=32)


class PartitionPlanningTests(unittest.TestCase):
    def test_serialization_and_invalid_contracts(self):
        native_confirmation().validate_space(6, 6)
        for config in configurations(expression()):
            self.assertEqual(TuningConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)
        config = configurations(expression())[0]
        for data in (dict(config.to_dict(), unknown=True), dict(config.to_dict(), partition=None)):
            with self.assertRaises(ValueError): TuningConfig.from_dict(data)
        for indices in ((-1,), (True,), (2, 2), (3, 2), (2.0,)):
            with self.assertRaises(ValueError): ExpressionPartition(config.partition.vector_schedule, indices)
        for vector in (Schedule(matrix_engine='sve', math_mode='fast', output_layout='strided'),
                       Schedule(matrix_engine='sve', threads=2, output_layout='strided'),
                       Schedule(matrix_engine='sve')):
            with self.assertRaises(ValueError): replace(config, partition=ExpressionPartition(vector))
        expanded = schedule_candidates((config,), axes={'tile': ((16, 32, 32), (16, 64, 32))})
        self.assertTrue(all(c.partition == config.partition for c in expanded))

    def test_boundaries_resources_and_source_generation_only(self):
        kernel, compiler = expression(), offline_compiler()
        for backend in ('llvm', 'c'):
            separated, _, greedy = configurations(kernel, backend)
            with patch('subprocess.run', side_effect=AssertionError('compiled during planning')):
                plans = [plan_composition(kernel, compiler=compiler, target=TARGET,
                    matrix_schedule=c.schedule, vector_schedule=c.partition.vector_schedule,
                    materialize=c.partition.materialize, backend=c.backend, workers=2)
                    for c in (separated, greedy)]
            self.assertEqual([len(p.stages) for p in plans], [2, 1])
            for plan in plans:
                estimate = plan.compilation_estimate
                self.assertEqual(estimate.workspace_bytes, plan.workspace_bytes)
                self.assertEqual(estimate.task_count, plan.estimate.task_count)
                self.assertEqual(estimate.source_bytes, sum(m.source_bytes for m in plan.estimate.members))
            self.assertGreater(plans[0].workspace_bytes, plans[1].workspace_bytes)
        for cuts in ((0,), (10000,)):
            with self.assertRaisesRegex(ValueError, 'canonical matrix'):
                plan_composition(kernel, compiler=compiler, target=TARGET, materialize=cuts)

    def test_single_gemm_cost_profiles_do_not_describe_entire_partitions(self):
        from types import SimpleNamespace
        from aks.tuning import _json
        from aks.tuning_proposals import TuningRequest
        kernel = expression()
        compiler = SimpleNamespace(identity={'test': 'only'}, inspect_gemm_execution=lambda *a, **kw: 'direct')
        request = TuningRequest(_json(dict(context=dict(kernel=kernel.to_dict(include_sources=False),
            target=TARGET.to_dict(), toolchain=compiler.identity),
            configurations=[c.to_dict() for c in configurations(kernel)])))
        self.assertEqual(request.gemm_profiles(compiler), (None, 'direct', None))

    def test_auto_discovery_adds_partitions_without_new_user_options(self):
        from types import SimpleNamespace
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        for kernel in (expression(), expression(n=129),
                       Kernel('multi', nn.softmax(input_tensor('a', (3, 5)) @ input_tensor('b', (5, 7)))
                              @ input_tensor('v', (7, 9)))):
            arrays = samples(kernel)
            with patch('aks.auto_schedule.tune', return_value='prepared') as tuner:
                tune_auto(kernel, arrays, compiler=compiler, target=TARGET, pool=pool,
                          reference=kernel.interpret(**arrays), rtol=1e-5, atol=1e-6,
                          environment={'memory': 'test-only'})
            configs = tuner.call_args.args[2]
            partitions = [c for c in configs if c.partition is not None]
            self.assertTrue(partitions)
            scratch = [c for c in partitions if c.partition._reuse_scratch and not c.schedule.k_pipeline
                       and not c.partition._bounded_preparation]
            self.assertLessEqual(len(scratch), 4)
            partitions = [c for c in partitions if not c.partition._reuse_scratch]
            for column_major in (False, True):
                family = [c for c in partitions if bool(c.partition.column_major) == column_major]
                ordinary = [c for c in family if not c.partition.reuse_preparations]
                self.assertLessEqual(sum(not c.schedule.k_pipeline for c in ordinary), 4)
                self.assertLessEqual(sum(c.schedule.k_pipeline for c in ordinary), 2)
                self.assertLessEqual(len(family), 2*len(ordinary))
                self.assertEqual(len(family), len(set(family)))
                for candidate in family:
                    self.assertIn(replace(candidate, partition=replace(candidate.partition,
                        reuse_preparations=False)), ordinary)
            self.assertTrue(any(c.partition.materialize for c in partitions))
        # An explicit pool remains a resource contract; no hidden thread creation.
        kernel = expression()
        arrays = samples(kernel)
        with patch('aks.auto_schedule.tune') as tuner:
            tune_auto(kernel, arrays, compiler=compiler, target=TARGET, reference=kernel.interpret(**arrays),
                      rtol=1e-5, atol=1e-6, environment={'memory': 'test-only'})
        self.assertEqual(tuner.call_args.args[2], plan_schedules(kernel, compiler=compiler, target=TARGET).configurations)


class PartitionTuningTests(unittest.TestCase):
    def setUp(self):
        fixture = test_group.GroupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.compiler, self.pool = fixture, fixture.compiler, fixture.pool
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.kernel = expression()
        self.arrays = samples(self.kernel)
        self.configs = configurations(self.kernel)
        self.options = dict(compiler=self.compiler, target=TARGET, pool=self.pool,
            reference=self.kernel.interpret(**self.arrays), rtol=1e-5, atol=1e-6,
            environment={'memory': 'synthetic-reference-only'}, rounds=2, repetitions=2,
            warmups=0, parallel_entry='python', preflight=PreflightPolicy())
        for context in (patch('aks.tuning.file_hash', return_value='0'*64),
                        patch('aks.tuning.Target.host', return_value=TARGET),
                        patch('aks.tuning.time.perf_counter_ns', side_effect=itertools.count(1, 1000))):
            context.start()
            self.addCleanup(context.stop)

    def run_tune(self, **options):
        return tune(self.kernel, self.arrays, self.configs, **dict(self.options, **options))

    def test_measures_whole_graph_and_retains_buffers_on_replay(self):
        result = self.run_tune()
        self.assertIsInstance(result.call, PreparedComposition)
        self.assertEqual(result.configuration, self.configs[0])
        self.assertEqual([r['status'] for r in result.report['candidates']], ['measured']*3)
        self.assertEqual([len(r['binaries']) for r in result.report['candidates']], [2, 1, 1])
        for row in result.report['candidates']:
            self.assertEqual(row['workspace_bytes'], row['preflight']['workspace_bytes'])
        for a in self.arrays.values(): a[...] *= .5
        np.testing.assert_allclose(result.call()[0], self.kernel.interpret(**self.arrays)[0], rtol=1e-5)
        self.assertFalse(self.fixture.errors)
        before = len(self.fixture.fixture.dispatches)
        result.call()
        self.assertEqual(len(self.fixture.fixture.dispatches)-before, 1)

    def test_save_restore_and_cache_reuse_preserve_partition(self):
        db = TuningDatabase(Path(self.temp.name)/'policies.sqlite3')
        result = tune_cached(self.kernel, self.arrays, self.configs, database=db, **self.options)
        path = Path(self.temp.name)/'report.json'
        result.save(path)
        self.assertEqual(load_tuning_report(path), result.report)
        restore_options = {k: v for k, v in self.options.items() if k not in ('rounds', 'repetitions', 'warmups', 'preflight')}
        with patch('aks.tuning.time.perf_counter_ns', side_effect=AssertionError('retimed')):
            restored = restore_tuning(path, self.kernel, self.arrays, self.configs, **restore_options)
            hit = tune_cached(self.kernel, self.arrays, self.configs, database=db, **self.options)
        self.assertTrue(restored.reused and hit.reused)
        self.assertEqual(hit.configuration.partition, result.configuration.partition)
        self.assertEqual(_report_key(hit.report), _report_key(result.report))
        bad = result.report
        bad['candidates'][0]['configuration']['partition']['version'] = 2
        with self.assertRaises(ValueError): _validate_report(bad)
        with self.assertRaisesRegex(ValueError, 'caller-approved'):
            restore_tuning(path, self.kernel, self.arrays, self.configs[1:], **restore_options)

    def test_shared_workspace_budget_counts_materialized_values(self):
        estimates = [_inspect_candidate(c, self.compiler, self.kernel, TARGET, self.pool) for c in self.configs]
        limit = max(e.workspace_bytes for e in estimates)
        workspace = np.empty(limit//4, 'f4')
        result = self.run_tune(workspace=workspace, workspace_limit=limit)
        self.assertEqual(result.report['retained_workspace_bytes'], limit)
        workspace.shape = (1, workspace.size)
        with self.assertRaisesRegex(ValueError, 'metadata'): result.call()
        workspace.shape = (-1,)
        small = min(e.workspace_bytes for e in estimates)
        result = self.run_tune(workspace=np.empty(small, 'u1'), workspace_limit=small)
        self.assertEqual(result.report['candidates'][0]['status'], 'workspace-skipped')
        self.assertEqual(result.report['candidates'][1]['status'], 'measured')

    def test_four_byte_workspace_retains_legal_direct_alternative(self):
        capacity = 4096
        backing = np.empty(capacity+8, 'u1')
        start = 4 if backing.ctypes.data % 8 == 0 else 0
        result = self.run_tune(workspace=backing[start:start+capacity], workspace_limit=capacity)
        self.assertEqual([r['status'] for r in result.report['candidates']],
                         ['unsupported', 'measured', 'unsupported'])

    def test_missing_pool_and_wrong_results_fail(self):
        with self.assertRaisesRegex(ValueError, 'explicit pool'): self.run_tune(pool=None)
        with self.assertRaises(AssertionError): self.run_tune(reference=(np.zeros((3, 7), 'f4'),))

    def test_native_timer_unwraps_the_entire_graph(self):
        from aks.native_timing import NativeTimer
        result = self.run_tune()
        timer = NativeTimer.__new__(NativeTimer)
        with patch.object(timer, '_measure_program', return_value=42) as measured:
            self.assertEqual(timer.measure(result.call, 7), 42)
        measured.assert_called_once_with(result.call.graph, 7)

    def test_duplicate_roots_are_reported_unsupported_without_breaking_direct_path(self):
        value = self.kernel.outputs[0]
        self.kernel = Kernel('duplicate_roots', (value, value))
        result = self.run_tune(reference=self.kernel.interpret(**self.arrays))
        self.assertEqual([r['status'] for r in result.report['candidates']],
                         ['unsupported', 'measured', 'unsupported'])


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm execution')
class NativePartitionTuningTests(unittest.TestCase):
    def test_native_multistage_workspace_and_empty_k(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'partition-multistage'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root/'kernels')
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    for k in (0, 5):
                        a, b, v = input_tensor('a', (3, k)), input_tensor('b', (k, 7)), input_tensor('v', (7, 9))
                        scores = (a @ b) * .125
                        kernel = Kernel('two_products', (nn.softmax(scores) @ v, scores.sum(1)))
                        arrays = samples(kernel)
                        logits = arrays['a'].astype('f8') @ arrays['b'].astype('f8') * .125
                        probabilities = np.exp(logits-logits.max(1, keepdims=True))
                        probabilities /= probabilities.sum(1, keepdims=True)
                        expected = (probabilities @ arrays['v'].astype('f8'), logits.sum(1))
                        configs = tuple(c for c in configurations(kernel, backend) if c.partition is not None)
                        size = max(_inspect_candidate(c, compiler, kernel, pool.target, pool).workspace_bytes for c in configs)
                        workspace = np.empty(size//8, 'f8')
                        result = tune(kernel, arrays, configs, compiler=compiler, pool=pool, target=pool.target,
                            reference=expected, rtol=3e-5, atol=3e-6, rounds=3, repetitions=4, warmups=1,
                            environment={'memory': 'default-first-touch'}, objective='native',
                            preflight=PreflightPolicy(), workspace=workspace, workspace_limit=size)
                        result.save(root/f'{backend}-k{k}.json')
                        self.assertEqual(result.report['retained_workspace_bytes'], size)
                        for actual, ref in zip(result.call(), expected):
                            np.testing.assert_allclose(actual, ref, rtol=3e-5, atol=3e-6)
                        print('PARTITION_MULTISTAGE_PASS', backend, k, flush=True)

    def test_native_search_cache_and_changed_input_replay(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'partition-tuning'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root/'kernels')
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    kernel = expression(17, 29, 13)
                    arrays = samples(kernel)
                    arrays['a'] = arrays['a'][:, ::-1]
                    def reference():
                        scores = arrays['a'].astype('f8') @ arrays['b'].astype('f8') * .125
                        values = np.exp(scores-scores.max(-1, keepdims=True))
                        return (values/values.sum(-1, keepdims=True),)
                    options = dict(compiler=compiler, backend=backend, target=pool.target, pool=pool,
                        reference=reference(), rtol=3e-5, atol=3e-6, environment={'memory': 'default-first-touch'},
                        rounds=4, repetitions=8, warmups=1, max_candidates=6, max_seconds=600,
                        objective='native', preflight=PreflightPolicy(), policy=native_confirmation())
                    db = TuningDatabase(root/(backend+'.sqlite3'))
                    result = tune_auto(kernel, arrays, database=db, **options)
                    result.save(root/(backend+'.json'))
                    self.assertTrue(any(r['status'] == 'measured' and 'partition' in r['configuration']
                                        for r in result.report['candidates']))
                    self.assertTrue(any(r['status'] == 'measured' and 'partition' not in r['configuration']
                                        for r in result.report['candidates']))
                    self.assertEqual(load_tuning_report(root/(backend+'.json')), result.report)
                    with patch('aks.native_timing.NativeTimer.measure', side_effect=AssertionError('retimed cache hit')):
                        restored = tune_auto(kernel, arrays, database=db, **options)
                    self.assertTrue(restored.reused)
                    for a in arrays.values(): a[...] *= .5
                    np.testing.assert_allclose(restored.call()[0], reference()[0], rtol=3e-5, atol=3e-6)
                    print('PARTITION_TUNING_PASS', backend, result.report['selected'], flush=True)


if __name__ == '__main__': unittest.main()
