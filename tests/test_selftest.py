"""Installed workflow checker reports actual scope and cannot hide failures."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks.__main__ import main
from aks.selftest import (_cases, _compare, _consume, _trace, run_checks,
                         _check_grid, _grid_inputs, _grid_portable, _GRID_CASE)
from aks.target import Target


class WorkflowCheckTests(unittest.TestCase):
    def test_workflows_lower_on_both_arm_backends(self):
        from aks import plan_composition, plan_schedules
        from test_auto_schedule import TARGET, offline_compiler
        compiler = offline_compiler()
        for case in _cases():
            graph = _trace(case)
            for backend in ('llvm', 'c'):
                with self.subTest(case=case.name, backend=backend):
                    if case.name == 'matrix-composition':
                        plan = plan_composition(graph, compiler=compiler, target=TARGET, backend=backend, workers=1)
                        self.assertGreater(len(plan.stages), 1)
                    else:
                        plan = plan_schedules(graph, compiler=compiler, target=TARGET, backend=backend)
                        self.assertTrue(plan.configurations)

    def test_portable_checks_do_not_construct_compiler(self):
        with tempfile.TemporaryDirectory() as temporary, patch('aks.runtime.Compiler', side_effect=AssertionError('compiler')):
            root = Path(temporary) / 'checks'
            report = run_checks(root)
            self.assertEqual(report['status'], 'passed', report['checks'])
            self.assertEqual(len(report['checks']), 6)
            self.assertIn(dict(name='portable/' + _GRID_CASE, status='passed'), report['checks'])
            self.assertEqual(report['checks'][-1]['status'], 'not_requested')
            self.assertFalse(report['release_accepted'])
            self.assertFalse(report['performance_qualified'])
            self.assertTrue(report['package_unchanged'])
            self.assertEqual(json.loads((root / 'report.json').read_text()), report)
            with self.assertRaises(FileExistsError):
                run_checks(root)

    def test_native_unavailable_is_blocked_not_passed(self):
        with tempfile.TemporaryDirectory() as temporary, patch('aks.selftest.Target.host', return_value=Target('x86_64-windows')):
            report = run_checks(Path(temporary) / 'checks', native=True)
            self.assertEqual(report['status'], 'blocked', report['checks'])
            self.assertEqual(report['checks'][-1]['name'], 'native/target')

    def test_target_probe_errors_are_reported(self):
        with tempfile.TemporaryDirectory() as temporary, patch('aks.selftest.Target.host', side_effect=OSError('capabilities')):
            report = run_checks(Path(temporary) / 'checks', native=True)
            self.assertEqual(report['status'], 'blocked')
            self.assertIn('capabilities', report['checks'][-1]['error'])

    def test_failures_are_not_hidden_by_later_checks(self):
        with tempfile.TemporaryDirectory() as temporary, patch('aks.selftest._portable', side_effect=[ValueError('broken'), None, None, None]):
            report = run_checks(Path(temporary) / 'checks')
            self.assertEqual(report['status'], 'failed')
            self.assertIn('broken', report['checks'][0]['error'])
            self.assertEqual(report['checks'][1]['status'], 'passed')

    def test_changed_implementation_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as temporary, patch('aks.selftest._identity', side_effect=[dict(sha256='a'), dict(sha256='b')]):
            report = run_checks(Path(temporary) / 'checks')
            self.assertEqual(report['status'], 'failed')
            self.assertFalse(report['package_unchanged'])

    def test_compiler_failure_is_not_a_skip(self):
        target = Target('aarch64-linux-gnu', features=('sve', 'sme', 'sme-f32f32'), sve_bits=512, sme_bits=512)
        with tempfile.TemporaryDirectory() as temporary, patch('aks.selftest.Target.host', return_value=target), \
                patch('aks.runtime.Compiler', side_effect=RuntimeError('compiler unavailable')):
            report = run_checks(Path(temporary) / 'checks', native=True)
            self.assertEqual(report['status'], 'failed')
            self.assertEqual(report['checks'][-1]['name'], 'native/toolchain')

    def test_native_matrix_requires_its_dtype_capability(self):
        target = Target('aarch64-linux-gnu', features=('sve', 'sme'), sve_bits=512, sme_bits=512)
        with tempfile.TemporaryDirectory() as temporary, patch('aks.selftest.Target.host', return_value=target), \
                patch('aks.runtime.Compiler', side_effect=AssertionError('must not compile')):
            report = run_checks(Path(temporary) / 'checks', native=True)
            self.assertEqual(report['status'], 'blocked')
            self.assertIn('sme-f32f32', report['checks'][-1]['error'])

    def test_comparison_checks_structure_shapes_and_dtypes(self):
        value = np.zeros(2, 'f4')
        _compare((value, [value]), (value.copy(), [value.copy()]))
        for other in ((value, (value,)), (value,), (value.astype('f8'), [value]), (np.zeros(3, 'f4'), [value])):
            with self.assertRaises(AssertionError):
                _compare(other, (value, [value]))
        with self.assertRaises(AssertionError):
            _compare(np.array([1], 'i4'), np.array([2], 'i4'))

    def test_grid_oracle_checks_destination_not_only_return(self):
        source, destination = _grid_inputs()
        totals = np.array([[source[i:i+3, j:j+8].sum()
                            for j in range(0, 19, 8)] for i in range(0, 7, 3)], 'f4')
        with self.assertRaises(AssertionError):
            _check_grid(totals, source, destination)
        destination[:] = source * 2 + 1
        _check_grid(totals, source, destination)
        destination[-1, -1] = -1
        with self.assertRaises(AssertionError):
            _check_grid(totals, source, destination)

    def test_grid_ir_roundtrip_and_mutable_replay(self):
        _grid_portable()

    def test_grid_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch('aks.selftest._grid_portable', side_effect=ValueError('grid failed')):
            report = run_checks(Path(temporary) / 'checks')
            self.assertEqual(report['status'], 'failed')
            self.assertEqual(report['checks'][-2]['name'], 'portable/' + _GRID_CASE)
            self.assertIn('grid failed', report['checks'][-2]['error'])

    def test_consumer_rejects_different_implementation_before_loading(self):
        with patch('aks.function_bundle.load_function', side_effect=AssertionError('must not load')):
            with self.assertRaisesRegex(RuntimeError, 'different package'):
                _consume('does-not-exist', _cases()[0].name, 'different')

    def test_cli_exit_codes_and_report(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()) as output:
            code = main(['check', '--output', str(Path(temporary) / 'checks')])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.getvalue())['mode'], 'portable')
        for status, code in (('blocked', 2), ('failed', 1)):
            with patch('aks.selftest.run_checks', return_value=dict(status=status, mode='native', checks=[])), redirect_stdout(io.StringIO()):
                self.assertEqual(main(['check', '--native', '--output', 'unused']), code)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled native target required')
class NativeWorkflowCheckTests(unittest.TestCase):
    def test_installed_workflow_check(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = run_checks(Path(temporary) / 'checks', native=True)
            self.assertEqual(report['status'], 'passed', report['checks'])
            self.assertEqual(len(report['checks']), 15)
            for backend in ('c', 'llvm'):
                self.assertIn(dict(name=backend + '/' + _GRID_CASE, status='passed'), report['checks'])


if __name__ == '__main__':
    unittest.main()
