import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (Kernel, Schedule, TuningConfig, input_tensor, restore_tuning, tune)
from aks.tuning import _json
import test_tuning as tuning_tests


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.fixture = tuning_tests.TuningTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.original = self.fixture.run_tune()
        self.path = Path(self.fixture.temp.name) / 'selection.json'
        self.original.save(self.path)
        self.fixture.builds.clear()
        self.fixture.calls.clear()

    def restore(self, **kwargs):
        f = self.fixture
        options = dict(compiler=f.compiler, reference=(f.x * 2,), rtol=0, atol=0,
                       environment={'memory': 'test-stub'}, target=f.target)
        options.update(kwargs)
        return restore_tuning(self.path, f.kernel, {'x': f.x}, f.configs, **options)

    def rewrite(self, mutate):
        report = self.original.report
        mutate(report)
        self.path.write_text(json.dumps({'report': report,
            'sha256': hashlib.sha256(_json(report).encode()).hexdigest()}))

    def test_only_winner_is_built_and_checked_without_search(self):
        f = self.fixture
        f.x[:] += 7
        before = self.path.read_bytes()
        with patch('aks.tuning.time.perf_counter_ns', side_effect=AssertionError('no retiming')):
            result = self.restore()
        self.assertEqual(f.builds, [self.original.configuration.schedule])
        self.assertEqual(f.calls, [self.original.configuration.schedule.tile[1]])
        self.assertTrue(result.reused)
        self.assertFalse(self.original.reused)
        self.assertEqual(result.report, self.original.report)
        self.assertEqual(self.path.read_bytes(), before)
        np.testing.assert_array_equal(result.call()[0], f.x * 2)

    def test_environment_toolchain_source_and_cpu_mismatch_fail_before_build(self):
        for field, value in (('environment', {'memory': 'different'}),
                             ('toolchain', {}), ('package', {}), ('host', 'another-host'),
                             ('cpus', [-1]), ('pool_cpus', [-1]), ('target', {})):
            with self.subTest(field=field):
                self.rewrite(lambda r: r['context'].__setitem__(field, value))
                with self.assertRaisesRegex(ValueError, 'context mismatch'): self.restore()
        self.assertFalse(self.fixture.builds)

    def test_dtype_shape_stride_and_kernel_are_matched(self):
        for field, value in (('inputs', {}), ('outputs', []), ('kernel', {})):
            self.rewrite(lambda r: r['context'].__setitem__(field, value))
            with self.assertRaisesRegex(ValueError, 'context mismatch'): self.restore()
        self.assertFalse(self.fixture.builds)

    def test_different_accuracy_or_unapproved_math_mode_cannot_be_restored(self):
        for options in ({'rtol': 1}, {'atol': 1}, {'rtol': True}, {'atol': float('nan')}):
            with self.assertRaises(ValueError): self.restore(**options)
        self.fixture.configs = (TuningConfig(Schedule(math_mode='fast')),)
        with self.assertRaisesRegex(ValueError, 'caller-approved'): self.restore()
        self.assertFalse(self.fixture.builds)

    def test_workspace_is_checked_before_and_after_build(self):
        self.rewrite(lambda r: r['candidates'][r['selected']].update(workspace_bytes=128))
        with self.assertRaisesRegex(ValueError, 'saved winner'): self.restore(workspace_limit=64)
        self.assertFalse(self.fixture.builds)
        self.rewrite(lambda r: None)
        self.fixture.workspaces = {16: 128}
        with self.assertRaisesRegex(ValueError, 'prepared winner'): self.restore(workspace_limit=64)
        self.assertFalse(self.fixture.calls)

    def test_wrong_current_results_abort(self):
        self.fixture.wrong = True
        with self.assertRaises(AssertionError): self.restore()

    def test_report_binary_paths_are_never_opened(self):
        self.rewrite(lambda r: r['candidates'][r['selected']].update(
            binaries=[{'path': '/untrusted/do-not-load.so', 'sha256': 'not-used'}]))
        result = self.restore()
        np.testing.assert_array_equal(result.call()[0], self.fixture.x * 2)

    def test_bad_reference_or_alias_does_not_build(self):
        for options in ({'reference': (np.zeros(7),)}, {'outputs': (self.fixture.x,)},
                        {'reference': (np.full(8, np.nan),)}, {'environment': {}},
                        {'workspace_limit': True}):
            with self.assertRaises((ValueError, TypeError)): self.restore(**options)
        self.assertFalse(self.fixture.builds)

    def test_context_change_during_build_aborts_before_execution(self):
        with patch('aks.tuning.Target.host', side_effect=[self.fixture.target,
                                                        type(self.fixture.target)('changed')]):
            with self.assertRaisesRegex(RuntimeError, 'target or CPU'): self.restore()
        self.assertFalse(self.fixture.calls)

    def test_corruption_is_rejected_without_build(self):
        self.path.write_text(self.path.read_text().replace('test-stub', 'other-stub'))
        with self.assertRaisesRegex(ValueError, 'checksum'): self.restore()
        self.assertFalse(self.fixture.builds)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeRestoreTests(unittest.TestCase):
    def test_both_backends_serial_parallel_cache_reuse_and_lifetime(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        cpus = CpuTopology.host().select(2, policy='compact')
        with tempfile.TemporaryDirectory() as directory:
            with NativePool(2, cpus=cpus, compiler=compiler) as pool:
                a, b = np.ones((17, 13), 'f4'), np.ones((13, 19), 'f4')
                kernel = Kernel('restore_gemm', input_tensor('a', a.shape) @ input_tensor('b', b.shape))
                for backend in ('llvm', 'c'):
                    for threads in (1, 2):
                        config = TuningConfig(Schedule(matrix_engine='sme', threads=threads), backend)
                        options = dict(compiler=compiler, pool=pool, target=pool.target,
                            rtol=1e-5, atol=1e-4, environment={'memory': 'caller-default-first-touch'})
                        result = tune(kernel, {'a': a, 'b': b}, (config,),
                            reference=(a.astype('f8') @ b.astype('f8'),), rounds=2, **options)
                        path = Path(directory) / f'{backend}-{threads}.json'
                        result.save(path)
                        # New values must be validated; cached code needs no compiler subprocess.
                        a[:] += .125
                        reference = a.astype('f8') @ b.astype('f8')
                        with patch('subprocess.run', side_effect=AssertionError('unexpected compilation')):
                            restored = restore_tuning(path, kernel, {'a': a, 'b': b}, (config,),
                                reference=(reference,), **options)
                        np.testing.assert_allclose(restored.call()[0], reference, rtol=1e-5, atol=1e-4)
                        self.assertTrue(restored.reused)
            with self.assertRaisesRegex(RuntimeError, 'closed'): restored.call()


if __name__ == '__main__': unittest.main()
