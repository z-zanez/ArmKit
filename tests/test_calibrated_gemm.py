"""Model integration with real lowering, synthetic costs and reference execution."""

import copy
from contextlib import redirect_stdout
from dataclasses import replace
import json
import io
import platform
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing  # Resolve the vendor SVE probe before blocking subprocesses.

from aks import (CalibratedGemmModel, Kernel, Schedule, TuningConfig, TuningRequest,
                 TuningDatabase, input_tensor, tune, tune_proposed)
from aks.calibrated_gemm import _binding_domain, _domain, _features, _fit, _layout, _report_request
from aks.runtime import Compiler
from aks.tuning_proposals import _KEY
from test_preparation import TARGET
from _synthetic_compiler import SyntheticCompiler


class _Executable:
    pass


class CalibratedGemmTests(unittest.TestCase):
    def setUp(self):
        platform.platform()  # Linux may query uname before compilation is blocked.
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.library = Path(self.temp.name) / 'synthetic-not-native.so'
        self.library.write_bytes(b'synthetic-reference-execution-only')
        self.kernel = Kernel('model_gemm', input_tensor('a', ('M', 'K')) @ input_tensor('b', ('K', 'N')))
        base = Schedule(matrix_engine='sme', tile=(16, 32, 32), pack_rhs=True)
        self.configs = (TuningConfig(base),
                        TuningConfig(replace(base, threads=4, task_rows=32, task_policy='static')),
                        TuningConfig(replace(base, threads=4, task_rows=32, task_policy='static', shared_packing=True)))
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
        self.reports = [self.search(n).report for n in (16, 32, 64, 96)]
        self.model = CalibratedGemmModel.fit(self.kernel, self.reports, compiler=self.compiler)
        self.builds.clear()

    def build(self, kernel, *, schedule, backend, target, **kwargs):
        self.builds.append(TuningConfig(schedule, backend))
        profile = self.compiler.inspect_gemm_execution(kernel, schedule=schedule, backend=backend,
                                                       target=target, include_sources=False)
        ns = float(np.dot(_features(profile), [100, 200, 50, 10, 1, .01, .001, .002]))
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

    def search(self, n, *, proposed=False, **options):
        a, b = np.ones((n, n), 'f4'), np.ones((n, n), 'f4')
        common = dict(compiler=self.compiler, reference=(a @ b,), rtol=0, atol=0,
                      environment={'memory': 'synthetic-calibration-only'}, target=TARGET,
                      pool=self.pool, rounds=4, repetitions=1, warmups=0, parallel_entry='python')
        common.update(options)
        if proposed:
            return tune_proposed(self.kernel, {'a': a, 'b': b}, self.configs,
                                 proposer=self.model.proposer(self.compiler), top_k=2, **common)
        return tune(self.kernel, {'a': a, 'b': b}, self.configs, **common)

    def request(self, n=48):
        return _report_request(self.search(n).report)

    def test_new_shape_prediction_is_calibrated_and_measured(self):
        request = self.request()
        proposal = self.model.propose(request, compiler=self.compiler)
        self.assertTrue(proposal.applicable, proposal.reason)
        self.assertTrue(all(p > 0 for p in proposal.predicted_ns))
        self.assertNotIn([48, 48, 48], self.model.data['domains'][0]['candidates'][0]['training_shapes'])
        self.builds.clear()
        result = self.search(48, proposed=True)
        self.assertEqual(len(self.builds), 2)
        self.assertEqual(result.report['context']['environment'][_KEY]['mode'], 'shortlist')
        self.assertIn(0, result.report['context']['environment'][_KEY]['retained'])
        np.testing.assert_array_equal(result.call()[0], np.full((48, 48), 48, 'f4'))

    def test_changed_entry_memory_package_workers_and_accuracy_fall_back(self):
        for changes in ('entry', 'memory', 'package', 'cpus', 'pool', 'accuracy', 'repetitions', 'storage', 'toolchain'):
            data = self.request().data
            if changes == 'entry': data['parallel_entry'] = 'native'
            if changes == 'memory': data['context']['environment']['memory'] = 'HBM'
            if changes == 'package': data['context']['package']['runtime.py'] = '0' * 64
            if changes == 'cpus': data['context']['cpus'] = [20]
            if changes == 'pool': data['context']['pool_cpus'] = [4, 5, 6, 7]
            if changes == 'accuracy': data['rtol'] = 1e-5
            if changes == 'repetitions': data['search']['repetitions'] = 8
            if changes == 'storage': data['workspace_policy'] = {'mode': 'caller-shared', 'capacity_bytes': 100000}
            if changes == 'toolchain': data['context']['toolchain']['version'] = 'other'
            with self.subTest(changes=changes):
                proposal = self.model.propose(TuningRequest(json.dumps(data)), compiler=self.compiler)
                self.assertFalse(proposal.applicable)
                self.assertEqual(proposal.reason, 'uncalibrated-context')
                self.assertEqual(proposal.predicted_ns, (None, None, None))

    def test_node_name_is_not_a_calibration_domain(self):
        data = self.request().data
        data['context']['host'] = 'different-node-same-contract'
        self.assertTrue(self.model.propose(TuningRequest(json.dumps(data)), compiler=self.compiler).applicable)

    def test_changed_input_aliases_do_not_reuse_disjoint_calibration(self):
        data = self.request().data
        bindings = data['context']['bindings']
        bindings['views'][1] = copy.deepcopy(bindings['views'][0])
        bindings['views'][2]['storage'] = 1
        bindings['storage_bytes'].pop(1)
        result = self.model.propose(TuningRequest(json.dumps(data)), compiler=self.compiler)
        self.assertFalse(result.applicable)
        self.assertEqual(result.reason, 'uncalibrated-context')

    def test_changed_expression_and_symbol_binding_rejected(self):
        data = self.request().data
        a, b = input_tensor('a', (48, 48)), input_tensor('b', (48, 48))
        data['context']['kernel'] = Kernel('model_gemm', (a @ b).relu()).to_dict(include_sources=False)
        result = self.model.propose(TuningRequest(json.dumps(data)), compiler=self.compiler)
        self.assertEqual(result.reason, 'unknown-program-family')
        data = self.request().data
        data['context']['inputs']['b']['shape'][0] = 49
        self.assertFalse(self.model.propose(TuningRequest(json.dumps(data)), compiler=self.compiler).applicable)
        wrong = Kernel('model_gemm', (self.kernel.outputs[0] * 2))
        with self.assertRaisesRegex(ValueError, 'template expression'):
            CalibratedGemmModel.fit(wrong, self.reports, compiler=self.compiler)

    def test_unknown_schedule_and_extrapolation_retain_full_search(self):
        result = self.search(128, proposed=True)
        self.assertEqual(result.report['max_candidates'], 3)
        self.assertIn('extrapolation', result.report['context']['environment'][_KEY]['prediction']['reason'])
        data = self.request().data
        data['configurations'][1]['schedule']['tile'] = [16, 64, 32]
        result = self.model.propose(TuningRequest(json.dumps(data)), compiler=self.compiler)
        self.assertFalse(result.applicable)
        self.assertIsNone(result.predicted_ns[1])

    def test_insufficient_shapes_do_not_certify_a_model(self):
        model = CalibratedGemmModel.fit(self.kernel, self.reports[:2], compiler=self.compiler)
        result = model.propose(self.request(24), compiler=self.compiler)
        self.assertFalse(result.applicable)
        self.assertEqual(result.reason, 'insufficient-shape-coverage')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            CalibratedGemmModel.fit(self.kernel, [self.reports[0]] * 3, compiler=self.compiler)

    def test_validation_error_and_sample_variation_disable_pruning(self):
        for field in ('validation_relative_error', 'sample_relative_spread', 'training_relative_error'):
            artifact = self.model.data
            artifact['domains'][0]['candidates'][0][field] = .9
            model = CalibratedGemmModel(artifact)
            with self.subTest(field=field):
                self.assertEqual(model.propose(self.request(), compiler=self.compiler).reason, 'uncertain-cost-model')

    def test_held_out_shape_does_not_enter_its_fit(self):
        from aks import calibrated_gemm
        calls = []
        def fit(x, y):
            calls.append(copy.deepcopy(x))
            return _fit(x, y)
        with patch.object(calibrated_gemm, '_fit', side_effect=fit):
            CalibratedGemmModel.fit(self.kernel, self.reports, compiler=self.compiler)
        self.assertEqual(len(calls), 5)
        self.assertEqual(len(calls[0]), 12)
        for fold in calls[1:]:
            self.assertEqual(len(fold), 9)
        self.assertTrue(all(c['validation_relative_error'] < .35 for c in self.model.data['domains'][0]['candidates']))

    def test_layout_normalization_preserves_physical_steps_and_permutations(self):
        c = lambda n, step=1: dict(shape=[n, n], strides=[n * 4 * step, 4 * step], dtype='<f4')
        self.assertEqual(_layout(c(16)), _layout(c(48)))
        self.assertNotEqual(_layout(c(16)), _layout(c(16, 2)))
        transposed = dict(shape=[16, 16], strides=[4, 64], dtype='<f4')
        self.assertNotEqual(_layout(c(16)), _layout(transposed))
        data = self.request().data
        data['context']['inputs']['a']['strides'] = [384, 8]
        self.assertEqual(self.model.propose(TuningRequest(json.dumps(data)), compiler=self.compiler).reason,
                         'uncalibrated-context')

    def test_cache_hit_uses_frozen_model_and_never_refits(self):
        db = TuningDatabase(Path(self.temp.name) / 'tuning.sqlite3')
        first = self.search(48, proposed=True, database=db)
        with patch('aks.calibrated_gemm._fit', side_effect=AssertionError('unexpected refit')):
            second = self.search(48, proposed=True, database=db)
            second.call()
        self.assertFalse(first.reused)
        self.assertTrue(second.reused)

    def test_snapshot_roundtrip_checksum_and_invalid_coefficients(self):
        path = Path(self.temp.name) / 'model.json'
        self.model.save(path)
        loaded = CalibratedGemmModel.load(path)
        self.assertEqual(loaded.digest, self.model.digest)
        self.assertEqual(loaded.propose(self.request(), compiler=self.compiler).model_sha256, self.model.digest)
        with self.assertRaises(FileExistsError): self.model.save(path)
        data = self.model.data
        data['domains'][0]['coefficients'][0] = -1
        with self.assertRaisesRegex(ValueError, 'coefficients'): CalibratedGemmModel(data)
        envelope = json.loads(path.read_text())
        envelope['model']['domains'][0]['coefficients'][0] += 1
        path.write_text(json.dumps(envelope))
        with self.assertRaisesRegex(ValueError, 'checksum'): CalibratedGemmModel.load(path)

    def test_corrupted_reports_are_not_calibration_data(self):
        reports = copy.deepcopy(self.reports)
        reports[0]['candidates'][0]['median_ns'] += 100
        with self.assertRaisesRegex(ValueError, 'summary'):
            CalibratedGemmModel.fit(self.kernel, reports, compiler=self.compiler)
        with self.assertRaisesRegex(ValueError, 'no measured'):
            CalibratedGemmModel.fit(self.kernel, [], compiler=self.compiler)

    def test_old_package_cannot_be_calibrated_with_new_lowering(self):
        reports = copy.deepcopy(self.reports)
        reports[0]['context']['package']['runtime.py'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'calibration implementation'):
            CalibratedGemmModel.fit(self.kernel, reports, compiler=self.compiler)

    def test_cli_fits_reports_offline_and_preserves_existing_outputs(self):
        from aks.__main__ import main
        from aks.tuning_proposals import _digest
        root = Path(self.temp.name)
        template_path = root / 'template.json'
        template_path.write_text(self.kernel.to_json(), encoding='utf-8')
        paths = []
        for i, report in enumerate(self.reports):
            path = root / f'report-{i}.json'
            path.write_text(json.dumps(dict(sha256=_digest(report), report=report)), encoding='utf-8')
            paths.append(str(path))
        output = root / 'cli-model.json'
        command = ['calibrate-gemm', str(template_path), *paths, '--output', str(output)]
        with (patch.object(Compiler, '__init__', side_effect=AssertionError('compiler discovery')),
              redirect_stdout(io.StringIO()) as capture):
            main(command)
        model = CalibratedGemmModel.load(output)
        self.assertEqual(json.loads(capture.getvalue())['sha256'], model.digest)
        with redirect_stdout(io.StringIO()) as capture:
            main(['inspect-model', str(output)])
        self.assertEqual(json.loads(capture.getvalue())['model'], model.data)
        original = output.read_bytes()
        with self.assertRaises(FileExistsError): main(command)
        self.assertEqual(output.read_bytes(), original)


class CalibrationBindingTests(unittest.TestCase):
    def test_shape_normalization_preserves_disjoint_exact_and_partial_aliases(self):
        from aks.group_tuning_state import binding_layout
        rows = []
        for n in (16, 32):
            a, b, out = (np.ones((n, n), 'f4') for _ in range(3))
            disjoint = _binding_domain(binding_layout((a, b, out)))
            exact = _binding_domain(binding_layout((a, a.view(), out)))
            reverse = _binding_domain(binding_layout((a[:, ::-1], b, out)))
            storage = np.ones((n, n+1), 'f4')
            partial = _binding_domain(binding_layout((storage[:, :-1], storage[:, 1:], out)))
            rows.append((disjoint, exact, reverse, partial))
            self.assertEqual(disjoint['kind'], 'shape-normalized-bindings')
            self.assertEqual(exact['kind'], 'shape-normalized-bindings')
            self.assertEqual(partial['kind'], 'exact-binding-layout')
            self.assertNotEqual(disjoint, exact)
            self.assertNotEqual(disjoint, reverse)
            b.flags.writeable = False
            self.assertNotEqual(disjoint, _binding_domain(binding_layout((a, b, out))))
        self.assertEqual(rows[0][:3], rows[1][:3])
        self.assertNotEqual(rows[0][3], rows[1][3])

    def test_binding_record_validation(self):
        from aks.group_tuning_state import binding_layout
        original = binding_layout((np.ones((4, 5), 'f4'),))
        for change in ('slot', 'offset', 'size', 'extra', 'order'):
            value = copy.deepcopy(original)
            if change == 'slot': value['views'][0]['storage'] = True
            elif change == 'offset': value['views'][0]['offset'] = 1
            elif change == 'size': value['storage_bytes'][0] = 100
            elif change == 'extra': value['views'][0]['unknown'] = 1
            else: value['storage_bytes'].append(0)
            with self.subTest(change=change), self.assertRaises(ValueError): _binding_domain(value)


if __name__ == '__main__':
    unittest.main()
