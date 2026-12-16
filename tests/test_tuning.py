import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import (Kernel, Schedule, Target, TuningConfig, fp32_gemm_candidates,
                 input_tensor, load_tuning_report, tune)
from aks.tuning import _json
from aks.tuning_rounds import paired_order as _order
from aks.tuning_rounds import balanced_order


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.library = Path(self.temp.name) / 'stub.so'
        self.library.write_bytes(b'test-only-not-native-code')
        self.x = np.arange(8, dtype=np.float32)
        self.kernel = Kernel('tune', input_tensor('x', (8,)) * 2)
        self.configs = tuple(TuningConfig(Schedule(tile=(16, n, 32))) for n in (32, 64, 16))
        self.clock, self.calls, self.builds = 0, [], []
        self.wrong, self.fail_after = False, None
        self.unsupported, self.workspaces = set(), {}
        self.compiler = SimpleNamespace(identity={'compiler': 'test-stub'}, build=self.build)
        self.target = Target.host()
        timer = patch('aks.tuning.time.perf_counter_ns', side_effect=lambda: self.clock)
        timer.start()
        self.addCleanup(timer.stop)

    def build(self, kernel, *, schedule, **kwargs):
        self.builds.append(schedule)
        width = schedule.tile[1]
        if width in self.unsupported:
            raise NotImplementedError('unsupported test schedule')
        executable = SimpleNamespace(workspace_bytes=self.workspaces.get(width, 0), library=self.library)
        def prepare(*, outputs, **inputs):
            def call():
                self.calls.append(width)
                self.clock += width * 100
                outputs[0][:] = inputs['x'] * (3 if self.wrong else 2)
                if self.fail_after and len(self.calls) >= self.fail_after:
                    outputs[0][0] = 999
                return outputs
            return call
        executable.prepare = prepare
        return executable

    def run_tune(self, **kwargs):
        options = dict(compiler=self.compiler, reference=(self.x * 2,), rtol=0, atol=0,
                       environment={'memory': 'test-stub'}, rounds=6, repetitions=3,
                       warmups=1, target=self.target)
        options.update(kwargs)
        return tune(self.kernel, {'x': self.x}, self.configs, **options)

    def test_selects_measured_candidate_and_retains_every_sample(self):
        result = self.run_tune()
        self.assertEqual(result.configuration, self.configs[2])
        self.assertEqual(result.report['selected'], 2)
        for i, row in enumerate(result.report['candidates']):
            self.assertEqual(row['samples_ns'], [self.configs[i].schedule.tile[1] * 100.] * 6)
        self.assertEqual(result.report['order_scheme'], 'adjacent-reverse-v1')
        self.assertEqual(result.report['order'], [balanced_order(3, i) for i in range(6)])
        np.testing.assert_array_equal(result.call()[0], self.x * 2)
        snapshot = result.report
        snapshot['selected'] = 0
        self.assertEqual(result.report['selected'], 2)

    def test_exclusive_persistence_and_explicit_context_match(self):
        result = self.run_tune()
        path = Path(self.temp.name) / 'record.json'
        result.save(path)
        self.assertEqual(load_tuning_report(path, context=result.report['context']), result.report)
        with self.assertRaises(FileExistsError): result.save(path)
        with self.assertRaisesRegex(ValueError, 'context mismatch'):
            load_tuning_report(path, context={'other': True})
        envelope = json.loads(path.read_text())
        envelope['report']['selected'] = 0
        path.write_text(json.dumps(envelope))
        with self.assertRaisesRegex(ValueError, 'checksum'): load_tuning_report(path)
        envelope['sha256'] = hashlib.sha256(_json(envelope['report']).encode()).hexdigest()
        path.write_text(json.dumps(envelope))
        with self.assertRaisesRegex(ValueError, 'winner'): load_tuning_report(path)

    def test_legacy_report_loads_with_its_original_measurement_order(self):
        with patch('aks.tuning.balanced_order', _order), \
             patch('aks.tuning.report_order', side_effect=lambda report, count, index: _order(count, index)):
            report = self.run_tune().report
        report.pop('order_scheme')
        path = Path(self.temp.name) / 'legacy.json'
        path.write_text(json.dumps({'report': report,
            'sha256': hashlib.sha256(_json(report).encode()).hexdigest()}))
        self.assertEqual(load_tuning_report(path), report)
        self.assertNotEqual(report['order'], [balanced_order(3, i) for i in range(6)])

    def test_unknown_or_mismatched_order_scheme_is_rejected(self):
        path = Path(self.temp.name) / 'order.json'
        for scheme in ('unknown', 'rotating-block-v1'):
            report = self.run_tune().report
            report['order_scheme'] = scheme
            path.write_text(json.dumps({'report': report,
                'sha256': hashlib.sha256(_json(report).encode()).hexdigest()}))
            with self.assertRaises(ValueError): load_tuning_report(path)

    def test_report_rejects_rewritten_medians_and_incomplete_order(self):
        result = self.run_tune()
        path = Path(self.temp.name) / 'invalid.json'
        for field in ('median', 'order'):
            report = result.report
            if field == 'median': report['candidates'][0]['median_ns'] = 1
            else: report['order'][0] = [0]
            path.write_text(json.dumps({'report': report, 'sha256': hashlib.sha256(_json(report).encode()).hexdigest()}))
            with self.assertRaises(ValueError): load_tuning_report(path)

    def test_wrong_result_aborts_instead_of_choosing_other_candidate(self):
        self.wrong = True
        with self.assertRaises(AssertionError): self.run_tune()
        self.assertEqual(len(self.builds), 1)

    def test_validates_timed_writes_not_only_warmup(self):
        self.fail_after = 8
        with self.assertRaises(AssertionError): self.run_tune()

    def test_budget_skips_recorded_without_compilation(self):
        result = self.run_tune(max_candidates=2)
        self.assertEqual(result.report['candidates'][2]['status'], 'budget-skipped')
        self.assertEqual(len(self.builds), 2)

    def test_workspace_budget_is_total_and_unsupported_is_recorded(self):
        self.workspaces = {32: 64, 64: 64, 16: 32}
        result = self.run_tune(workspace_limit=96)
        self.assertEqual(result.report['candidates'][1]['status'], 'workspace-skipped')
        self.assertEqual(result.report['retained_workspace_bytes'], 96)
        self.unsupported = {64}
        result = self.run_tune()
        self.assertEqual(result.report['candidates'][1]['status'], 'unsupported')

    def test_no_candidate_and_time_exhaustion_fail(self):
        self.unsupported = {16, 32, 64}
        with self.assertRaisesRegex(RuntimeError, 'unsupported test schedule'): self.run_tune()
        self.unsupported.clear()
        with patch('aks.tuning.time.perf_counter', side_effect=range(100)):
            with self.assertRaises(TimeoutError): self.run_tune(max_seconds=5)

    def test_invalid_arguments_fail_before_compile(self):
        for kwargs in ({'rounds': 1}, {'repetitions': 0}, {'max_candidates': True},
                       {'max_seconds': float('inf')}, {'atol': -1}, {'environment': {}},
                       {'reference': (np.zeros(7),)}, {'outputs': (self.x,)}):
            with self.assertRaises((ValueError, TypeError)): self.run_tune(**kwargs)
        self.assertFalse(self.builds)
        self.configs = (self.configs[0], self.configs[0])
        with self.assertRaisesRegex(ValueError, 'duplicate'): self.run_tune()

    def test_math_contract_and_parallel_budget_cannot_be_mixed(self):
        self.configs = (self.configs[0], TuningConfig(Schedule(math_mode='fast')))
        with self.assertRaisesRegex(ValueError, 'math-mode'): self.run_tune()
        self.configs = (TuningConfig(Schedule(threads=2)),)
        with self.assertRaisesRegex(ValueError, 'pool'): self.run_tune()

    def test_candidate_generation_has_no_size_lookup_and_respects_features(self):
        self.assertEqual(fp32_gemm_candidates(Target('other')), ())
        target = Target('aarch64-linux-gnu', features=('sme', 'sve', 'sve2', 'sme-f32f32'),
                        sve_bits=512, sme_bits=512)
        configs = fp32_gemm_candidates(target, threads=4)
        self.assertEqual(len(configs), 20)
        self.assertEqual(len({_json(c.to_dict()) for c in configs}), 20)
        self.assertEqual({c.schedule.threads for c in configs}, {1, 4})
        with self.assertRaises(ValueError): fp32_gemm_candidates(target, threads=0)

    def test_bfloat_contracts_cannot_mix_even_before_compilation(self):
        self.configs = (self.configs[0], TuningConfig(Schedule(matrix_engine='sme', bf16_mode='sme-standard')))
        with self.assertRaisesRegex(ValueError, 'BF16 numerical contracts'): self.run_tune()
        self.assertFalse(self.builds)

    def test_rehashed_report_cannot_mix_bfloat_contracts(self):
        report = self.run_tune().report
        row = report['candidates'][1]['configuration']['schedule']
        row.update(matrix_engine='sme', bf16_mode='sme-standard')
        path = Path(self.temp.name) / 'mixed.json'
        path.write_text(json.dumps({'report': report, 'sha256': hashlib.sha256(_json(report).encode()).hexdigest()}))
        with self.assertRaisesRegex(ValueError, 'BF16 numerical contracts'): load_tuning_report(path)

    def test_integer_checks_are_exact_even_with_large_tolerance(self):
        self.x = np.arange(8, dtype=np.int32)
        self.kernel = Kernel('integer_tune', input_tensor('x', (8,), 'i32') * 2)
        self.run_tune(rtol=1e9, atol=1e9)
        self.wrong = True
        with self.assertRaises(AssertionError): self.run_tune(rtol=1e9, atol=1e9)


@unittest.skipUnless(importlib.util.find_spec('ml_dtypes'), 'optional BF16 dtype provider required')
class BFloatOutputTuningTests(unittest.TestCase):
    def test_bfloat_comparison_widens_exactly_before_numpy_promotion(self):
        from aks import bfloat16_dtype
        from aks.tuning import _validate
        values = np.arange(8, dtype='f4').astype(bfloat16_dtype())
        compare = np.testing.assert_allclose
        for output, reference in ((values, values.copy()), (values.astype('f4'), values),
                                  (values, values.astype('f4'))):
            with patch('numpy.testing.assert_allclose', wraps=compare) as checked:
                _validate((output,), (reference,), 0, 0)
            actual, expected = checked.call_args.args
            self.assertEqual(actual.dtype, np.dtype('f4'))
            self.assertEqual(expected.dtype, np.dtype('f4'))
            np.testing.assert_array_equal(actual, values.astype('f4'))
            np.testing.assert_array_equal(expected, values.astype('f4'))

    def test_bfloat_output_is_poisoned_with_nan(self):
        from aks import bfloat16_dtype
        from aks.tuning import _poison, _validate
        output = np.zeros(8, bfloat16_dtype())
        reference = np.zeros(8, 'f4')
        _poison((output,), (reference,))
        self.assertTrue(np.isnan(output).all())
        with self.assertRaises(AssertionError): _validate((output,), (reference,), 0, 0)
        output[:] = reference
        _validate((output,), (reference,), 0, 0)

    def test_bfloat_tuning_checks_timed_writes(self):
        from aks import bfloat16_dtype
        fixture = TuningTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.x = np.arange(8, dtype='f4').astype(bfloat16_dtype())
        fixture.kernel = Kernel('bfloat_output', input_tensor('x', (8,), 'bf16') * 2)
        fixture.run_tune()
        fixture.wrong = True
        with self.assertRaises(AssertionError): fixture.run_tune()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeTuningTests(unittest.TestCase):
    def test_dual_backend_serial_and_managed_search(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        cpus = CpuTopology.host().select(2, policy='compact')
        with NativePool(2, cpus=cpus, compiler=compiler) as pool:
            target = pool.target
            m, n, k = 17, 33, 19
            kernel = Kernel('native_tuning', input_tensor('a', (m, k)) @ input_tensor('b', (k, n)))
            rng = np.random.default_rng(217)
            a, b = rng.uniform(-1, 1, (m, k)).astype('f4'), rng.uniform(-1, 1, (k, n)).astype('f4')
            expected = a.astype('f8') @ b.astype('f8')
            for backend in ('llvm', 'c'):
                choices = fp32_gemm_candidates(target, backend=backend, threads=2)
                configs = (choices[0], choices[2], choices[-4])
                result = tune(kernel, {'a': a, 'b': b}, configs, compiler=compiler,
                    pool=pool, target=target, reference=(expected,), rtol=1e-5, atol=5e-5,
                    environment={'memory': 'caller-default-first-touch'}, rounds=6,
                    repetitions=2, max_seconds=240)
                self.assertEqual(len(result.report['candidates']), 3)
                np.testing.assert_allclose(result.call()[0], expected, rtol=1e-5, atol=5e-5)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'tuning.json'
                    result.save(path)
                    self.assertEqual(load_tuning_report(path), result.report)


if __name__ == '__main__':
    unittest.main()
