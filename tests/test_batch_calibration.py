"""Batch calibration contract with real profiles and synthetic reference timing.

These tests validate search behavior, not native performance or measured traffic.
"""

import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing

from aks import (CalibratedGemmModel, Kernel, Schedule, TuningConfig, TuningDatabase,
                 TuningRequest, input_tensor, tune, tune_proposed)
from aks.calibrated_gemm import _features, _fit, _layout, _report_request
from aks.runtime import Compiler
from aks.tuning_proposals import _KEY
from test_preparation import TARGET
from test_calibrated_gemm import _Executable
from _synthetic_compiler import SyntheticCompiler


class BatchCalibrationTests(unittest.TestCase):
    def setUp(self):
        platform.platform()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.library = Path(self.temp.name) / 'synthetic-not-native.so'
        self.library.write_bytes(b'synthetic-reference-execution-only')
        self.kernel = Kernel('batch_model', input_tensor('a', ('B', 1, 16, 32))
                             @ input_tensor('b', (1, 'H', 32, 32)))
        base = Schedule(matrix_engine='sme', pack_rhs=True)
        parallel = replace(base, threads=4, task_shape=(1, 0, 0, 0))
        self.configs = tuple(TuningConfig(s) for s in
                             (base, parallel, replace(parallel, shared_packing=True)))
        self.pool = SimpleNamespace(cpus=(0, 1, 2, 3))
        self.compiler = SyntheticCompiler.__new__(SyntheticCompiler)
        self.compiler.identity = {'triple': 'aarch64-linux-gnu', 'version': 'BiSheng LLVM 17.0.6'}
        self.compiler.build = self.build
        self.clock, self.builds = 0., []
        for guard in (patch('aks.tuning.time.perf_counter_ns', side_effect=lambda: self.clock),
                      patch('aks.target.Target.host', return_value=TARGET),
                      patch.object(self.compiler, '_source', side_effect=AssertionError('source emission')),
                      patch('subprocess.run', side_effect=AssertionError('compilation'))):
            guard.start()
            self.addCleanup(guard.stop)
        self.reports = [self.search(b, h).report for b, h in ((2, 3), (4, 5), (6, 7), (8, 9))]
        self.model = CalibratedGemmModel.fit(self.kernel, self.reports, compiler=self.compiler)
        self.builds.clear()

    def build(self, kernel, *, schedule, backend, target, **kwargs):
        self.builds.append(TuningConfig(schedule, backend))
        profile = self.compiler.inspect_gemm_execution(kernel, schedule=schedule, backend=backend,
                                                       target=target, include_sources=False)
        ns = float(np.dot(_features(profile, 2), [100, 200, 50, 10, 1, .01, 3, .02, .001, .002]))
        exe = _Executable()
        exe.library, exe.workspace_bytes, exe.children = self.library, profile['workspace_bytes'], (exe,)
        def prepare(*, outputs, a, b, **options):
            def call():
                self.clock += ns
                outputs[0][:] = a @ b
                return outputs
            return call
        exe.prepare = exe.prepare_launch = prepare
        return exe

    def search(self, b=5, h=6, *, proposed=False, **options):
        a, rhs = np.ones((b, 1, 16, 32), 'f4'), np.ones((1, h, 32, 32), 'f4')
        common = dict(compiler=self.compiler, reference=(a @ rhs,), rtol=0, atol=0,
                      environment={'memory': 'synthetic-batch-only'}, target=TARGET,
                      pool=self.pool, rounds=4, repetitions=1, warmups=0, parallel_entry='python')
        common.update(options)
        if proposed:
            return tune_proposed(self.kernel, {'a': a, 'b': rhs}, self.configs,
                                 proposer=self.model.proposer(self.compiler), top_k=2, **common)
        return tune(self.kernel, {'a': a, 'b': rhs}, self.configs, **common)

    def request(self, b=5, h=6):
        return _report_request(self.search(b, h).report)

    def test_batch_shape_coverage_and_measured_shortlist(self):
        artifact = self.model.data
        self.assertEqual(artifact['version'], 2)
        self.assertEqual(len(artifact['features']), 10)
        self.assertEqual(artifact['validation'], 'leave-one-batch-shape-out-development')
        self.assertFalse(artifact['performance_accepted'])
        self.assertEqual(len(artifact['domains']), 1)
        for candidate in artifact['domains'][0]['candidates']:
            self.assertEqual(candidate['shape_count'], 4)
            self.assertEqual(candidate['shape_lower'], [2, 3, 16, 32, 32])
            self.assertNotIn([5, 6, 16, 32, 32], candidate['training_shapes'])
        proposal = self.model.propose(self.request(), compiler=self.compiler)
        self.assertTrue(proposal.applicable, proposal.reason)
        self.assertTrue(all(p > 0 for p in proposal.predicted_ns))
        self.builds.clear()
        result = self.search(proposed=True)
        self.assertEqual(len(self.builds), 2)
        saved = result.report['context']['environment'][_KEY]
        self.assertEqual(saved['mode'], 'shortlist')
        self.assertIn(0, saved['retained'])
        np.testing.assert_array_equal(result.call()[0], np.full((5, 6, 16, 32), 32, 'f4'))

    def test_folds_hold_out_batch_axes_not_just_matrix_dimensions(self):
        calls = []
        def fit(x, y):
            calls.append(copy.deepcopy(x))
            return _fit(x, y)
        with patch('aks.calibrated_gemm._fit', side_effect=fit):
            CalibratedGemmModel.fit(self.kernel, self.reports, compiler=self.compiler)
        self.assertEqual([len(c) for c in calls], [12, 9, 9, 9, 9])
        for fold in calls[1:]:
            removed = [row for row in calls[0] if row not in fold]
            self.assertEqual(len(removed), 3)
        model = CalibratedGemmModel.fit(self.kernel, self.reports[:2], compiler=self.compiler)
        self.assertEqual(model.propose(self.request(3, 4), compiler=self.compiler).reason,
                         'insufficient-shape-coverage')

    def test_batch_extrapolation_and_changed_layout_fall_back(self):
        for shape in ((10, 6), (5, 10)):
            proposal = self.model.propose(self.request(*shape), compiler=self.compiler)
            self.assertFalse(proposal.applicable)
            self.assertIn('extrapolation', proposal.reason)
        result = self.search(10, 6, proposed=True)
        self.assertEqual(result.report['max_candidates'], 3)
        data = self.request().data
        data['context']['inputs']['a']['strides'][-1] *= -1
        proposal = self.model.propose(TuningRequest(json.dumps(data)), compiler=self.compiler)
        self.assertEqual(proposal.reason, 'uncalibrated-context')

    def test_snapshot_contract_rejects_rank_and_version_tampering(self):
        path = Path(self.temp.name) / 'model.json'
        self.model.save(path)
        self.assertEqual(CalibratedGemmModel.load(path).digest, self.model.digest)
        for change in ('version', 'features', 'coefficients', 'bounds', 'coverage', 'template'):
            data = self.model.data
            entry = data['domains'][0]
            candidate = entry['candidates'][0]
            if change == 'version': data['version'] = 1
            if change == 'features': data['features'].pop()
            if change == 'coefficients': entry['coefficients'].pop()
            if change == 'bounds': candidate['shape_lower'] = candidate['shape_lower'][-3:]
            if change == 'coverage': candidate['training_shapes'][0] = [16, 32, 32]
            if change == 'template':
                data['template'] = Kernel('rank_two', input_tensor('a', (16, 32))
                                          @ input_tensor('b', (32, 32))).to_dict(include_sources=False)
            with self.subTest(change=change), self.assertRaises(ValueError):
                CalibratedGemmModel(data)
        for data in ({}, [], {'version': 2, 'kind': 'public-gemm-phase-cost', 'template': {}}):
            with self.assertRaises(ValueError): CalibratedGemmModel(data)

    def test_cache_and_uncertainty_preserve_measured_selection(self):
        db = TuningDatabase(Path(self.temp.name) / 'tuning.sqlite3')
        first = self.search(proposed=True, database=db)
        with patch('aks.calibrated_gemm._fit', side_effect=AssertionError('unexpected refit')):
            second = self.search(proposed=True, database=db)
            second.call()
        self.assertFalse(first.reused)
        self.assertTrue(second.reused)
        for field in ('validation_relative_error', 'sample_relative_spread', 'training_relative_error'):
            data = self.model.data
            data['domains'][0]['candidates'][0][field] = .9
            model = CalibratedGemmModel(data)
            self.assertEqual(model.propose(self.request(), compiler=self.compiler).reason, 'uncertain-cost-model')


class BatchCalibrationFeatureTests(unittest.TestCase):
    def test_singleton_layout_generalization_keeps_physical_guards(self):
        def spec(array):
            return dict(shape=list(array.shape), strides=list(array.strides), dtype=array.dtype.str)
        a = np.ones((2, 1, 16, 32), 'f4')
        b = np.ones((8, 1, 16, 32), 'f4')
        original = _layout(spec(a), version=2)
        self.assertEqual(original, _layout(spec(b), version=2))
        self.assertNotEqual(_layout(spec(a)), _layout(spec(b)))
        for variant in (a[..., ::-1], a.transpose(0, 1, 3, 2), a.transpose(1, 0, 2, 3),
                        np.broadcast_to(a[0:1], a.shape)):
            self.assertNotEqual(original, _layout(spec(variant), version=2))
        changed = spec(a)
        changed['strides'][1] += 4
        self.assertNotEqual(original, _layout(changed, version=2))
        empty = spec(np.empty((0, 1, 16, 32), 'f4'))
        self.assertEqual(_layout(empty, version=2), empty)

    def test_uneven_worker_features_use_stage_critical_loads(self):
        from test_batch_profile import graph, base
        from test_auto_schedule import offline_compiler
        compiler = offline_compiler()
        kernel = graph(left=(5,), right=())
        for policy in ('static', 'dynamic', 'caller'):
            for shared in (False, True):
                schedule = replace(base(), threads=2, task_shape=(2, 0, 0),
                                   task_policy=policy, shared_packing=shared)
                profile = compiler.inspect_gemm_execution(kernel, schedule=schedule, target=TARGET,
                                                          include_sources=False)
                features = _features(profile, 2)
                fields = ('preparation_capacity_bytes', 'preparation_executions',
                          'preparation_byte_budget', 'logical_operations')
                expected = []
                for field in fields:
                    total = 0
                    for group in profile['groups']:
                        values = [task[field] for task in group['tasks']]
                        if policy == 'caller': load = sum(values)
                        elif policy == 'dynamic': load = max(max(values, default=0), sum(values)/2)
                        else:
                            split = (len(values)+1)//2
                            load = max(sum(values[:split]), sum(values[split:]))
                        total += load
                    expected.append(total)
                self.assertEqual(features[5:9], expected)
                self.assertEqual(features[9], 0)
                with self.assertRaises(NotImplementedError): _features(profile)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled LX2 batch calibration required')
class NativeBatchCalibrationTests(unittest.TestCase):
    def test_public_reports_holdout_cache_and_frozen_model(self):
        from aks import CpuTopology, load_tuning_report
        from aks.pool import NativePool
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'batch-calibration'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root/'kernels')
            kernel = Kernel('native_batch_calibration', input_tensor('a', ('B', 1, 17, 19))
                            @ input_tensor('b', (1, 'H', 19, 33)))
            base = Schedule(matrix_engine='sme', pack_rhs=True)
            parallel = replace(base, threads=2, task_shape=(1, 0, 0, 0))
            rng = np.random.default_rng(531)
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    configs = tuple(TuningConfig(s, backend) for s in
                                    (base, parallel, replace(parallel, shared_packing=True)))
                    def search(b, h, model=None, database=None):
                        arrays = dict(a=rng.uniform(-1, 1, (b, 1, 17, 19)).astype('f4'),
                                      b=rng.uniform(-1, 1, (1, h, 19, 33)).astype('f4'))
                        expected = arrays['a'].astype('f8') @ arrays['b'].astype('f8')
                        options = dict(compiler=compiler, pool=pool, target=pool.target,
                                       reference=(expected,), rtol=1e-5, atol=5e-5,
                                       environment={'memory': 'caller-default-first-touch'},
                                       rounds=6, repetitions=2, warmups=1, parallel_entry='native')
                        if model is None:
                            result = tune(kernel, arrays, configs, **options)
                        else:
                            result = tune_proposed(kernel, arrays, configs, **options, database=database,
                                                   proposer=model.proposer(compiler), top_k=2)
                        np.testing.assert_allclose(result.call()[0], expected, rtol=1e-5, atol=5e-5)
                        return result
                    reports = []
                    for b, h in ((2, 3), (4, 5), (6, 7), (8, 9)):
                        result = search(b, h)
                        path = root/f'{backend}-{b}-{h}.json'
                        result.save(path)
                        reports.append(load_tuning_report(path))
                        self.assertTrue(all(c['status'] == 'measured' for c in result.report['candidates']))
                    model = CalibratedGemmModel.fit(kernel, reports, compiler=compiler)
                    model.save(root/f'{backend}-model.json')
                    frozen = CalibratedGemmModel.load(root/f'{backend}-model.json')
                    self.assertEqual(frozen.digest, model.digest)
                    for domain in frozen.data['domains']:
                        for candidate in domain['candidates']:
                            self.assertNotIn([5, 6, 17, 33, 19], candidate['training_shapes'])
                    db = TuningDatabase(root/f'{backend}-tuning.sqlite3')
                    heldout = search(5, 6, frozen, db)
                    heldout.save(root/f'{backend}-heldout.json')
                    proposal = frozen.propose(_report_request(heldout.report), compiler=compiler)
                    saved = heldout.report['context']['environment'][_KEY]
                    self.assertIn(0, saved['retained'])
                    if not proposal.applicable:
                        self.assertEqual(len(saved['retained']), len(configs))
                    self.assertTrue(all(c['status'] == 'measured' for c in heldout.report['candidates']))
                    with patch('aks.calibrated_gemm._fit', side_effect=AssertionError('unexpected refit')):
                        reused = search(5, 6, frozen, db)
                    self.assertTrue(reused.reused)
                    reused.save(root/f'{backend}-reused.json')


if __name__ == '__main__': unittest.main()
