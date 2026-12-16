import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import (Kernel, Target, input_tensor, plan_schedules, tune_auto,
                 load_tuning_report, ConfirmationPolicy)
from aks.runtime import Compiler


TARGET = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-f32f32',
    'sme-i8i32', 'sme-f16f32', 'sme-b16f32'), sve_bits=512, sme_bits=512)


def offline_compiler():
    compiler = Compiler.__new__(Compiler)
    compiler.identity = {'triple': 'aarch64-linux-gnu', 'version': 'BiSheng LLVM 17.0.6'}
    compiler.toolchain = SimpleNamespace(compiler='offline-clang', flags=())
    return compiler


class ScheduleDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.compiler = offline_compiler()

    def plan(self, kernel, **kwargs):
        return plan_schedules(kernel, compiler=self.compiler, target=TARGET, **kwargs)

    def test_expression_reduction_and_region_legality(self):
        from aks import cond
        x = input_tensor('x', (9, 131))
        values = (x.tanh(), x.exp(), x / (x*x).sum(1, keepdims=True).sqrt(),
                  cond(input_tensor('flag', (), 'bool'),
                       lambda a: a.tanh(), lambda a: a + 1, captures=(x,)))
        for value in values:
            for backend in ('llvm', 'c'):
                with patch('subprocess.run', side_effect=AssertionError('planner executed a process')):
                    plan = self.plan(Kernel('expression', value), backend=backend)
                self.assertTrue(plan.configurations)
                self.assertTrue(all(c.schedule.matrix_engine == 'sve' for c in plan.configurations))
                self.assertFalse(plan.report['performance_predicted'])
                self.assertFalse(plan.report['compilation_performed'])
                self.assertEqual(len(plan.configurations), len(set(json.dumps(c.to_dict(), sort_keys=True)
                                                                 for c in plan.configurations)))

    def test_matrix_types_and_explicit_bfloat_contract(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            k = Kernel('matrix', input_tensor('a', (19, 37), dtype) @ input_tensor('b', (37, 29), dtype))
            mode = 'sme-standard' if dtype == 'bf16' else 'strict'
            plan = self.plan(k, bf16_mode=mode)
            self.assertTrue(any(c.schedule.matrix_engine == 'sme' for c in plan.configurations))
            self.assertTrue(all(c.schedule.bf16_mode == mode for c in plan.configurations))
            if dtype == 'bf16':
                strict = self.plan(k)
                self.assertTrue(any(c.schedule.matrix_engine == 'sme' for c in strict.configurations))
                self.assertTrue(all(c.schedule.bf16_mode == 'strict' for c in strict.configurations))

    def test_parallel_retains_serial_and_reasons(self):
        k = Kernel('elementwise', input_tensor('x', (9, 131)).tanh())
        plan = self.plan(k, threads=2)
        serial = [c for c in plan.configurations if c.schedule.threads == 1]
        parallel = [c for c in plan.configurations if c.schedule.threads == 2]
        self.assertEqual(len(serial), 4)
        self.assertEqual({c.schedule.task_policy for c in parallel}, {'caller', 'static', 'dynamic'})
        self.assertEqual(plan.configurations[:len(serial)], tuple(serial))
        for row in plan.report['candidates']:
            self.assertIn('estimate' if row['status'] != 'unsupported' else 'reason', row)

    def test_sme_standard_rejects_non_bfloat_matrix_requests(self):
        values = [input_tensor('x', (17,)).tanh()]
        for dtype in ('f32', 'f16', 'i8'):
            values.append(input_tensor('a', (3, 5), dtype) @ input_tensor('b', (5, 7), dtype))
        for value in values:
            with self.assertRaisesRegex(ValueError, 'one BF16 matrix product'):
                self.plan(Kernel('invalid_bfloat_mode', value), bf16_mode='sme-standard')

    def test_workspace_budget_and_scalar_fallback_are_explicit(self):
        k = Kernel('matrix', input_tensor('a', (19, 37)) @ input_tensor('b', (37, 29)))
        plan = self.plan(k, workspace_limit=0)
        self.assertTrue(any(r['status'] == 'workspace-skipped' for r in plan.report['candidates']))
        for row in plan.report['candidates']:
            if row['status'] == 'eligible': self.assertEqual(row['estimate']['workspace_bytes'], 0)
        no_arm = plan_schedules(k, compiler=self.compiler, target=Target('aarch64-linux-gnu'))
        self.assertEqual([c.schedule.matrix_engine for c in no_arm.configurations], ['scalar'])
        self.assertEqual(len(no_arm.report['candidates']), 1)

    def test_invalid_inputs_and_internal_errors_are_not_suppressed(self):
        k = Kernel('elementwise', input_tensor('x', (17,)) + 1)
        for options in (dict(threads=0), dict(threads=True), dict(backend='cuda'),
                        dict(workspace_limit=-1), dict(bf16_mode='fast')):
            with self.assertRaises(ValueError): self.plan(k, **options)
        with self.assertRaises(ValueError): self.plan(Kernel('symbolic', input_tensor('x', ('N',)) + 1))
        with patch.object(self.compiler, 'inspect', side_effect=RuntimeError('internal defect')):
            with self.assertRaisesRegex(RuntimeError, 'internal defect'): self.plan(k)
        with patch.object(self.compiler, 'inspect', side_effect=NotImplementedError('unsupported')):
            self.assertFalse(self.plan(k).configurations)

    def test_plan_is_immutable_and_deterministic(self):
        k = Kernel('elementwise', input_tensor('x', (17,)) + 1)
        plan = self.plan(k)
        data = plan.report
        data['candidates'].clear()
        self.assertTrue(plan.configurations)
        self.assertEqual(plan.report, self.plan(k).report)

    def test_wrapper_binds_and_preserves_contract(self):
        k = Kernel('symbolic', input_tensor('x', ('B', 'N')).tanh())
        values = {'x': np.ones((9, 131), 'f4')}
        env = {'memory': 'caller-default'}
        with patch('aks.auto_schedule.tune', return_value='selected') as tuner:
            result = tune_auto(k, values, compiler=self.compiler, target=TARGET,
                reference=(np.tanh(values['x']),), rtol=1e-6, atol=1e-6,
                environment=env, pool=SimpleNamespace(cpus=(2, 3)))
        self.assertEqual(result, 'selected')
        args, options = tuner.call_args
        self.assertTrue(args[0].is_concrete)
        self.assertEqual(options['policy'], ConfirmationPolicy(reference_index=0))
        self.assertEqual(options['environment']['aks_schedule_discovery']['threads'], 2)
        self.assertNotIn('aks_schedule_discovery', env)
        self.assertTrue(any(c.schedule.threads == 2 for c in args[2]))
        for bad in ({}, {'aks_schedule_discovery': {}}):
            with self.assertRaises(ValueError):
                tune_auto(k, values, compiler=self.compiler, target=TARGET, reference=(),
                          rtol=0, atol=0, environment=bad)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm validation')
class NativeAutoScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'auto-schedule'
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_real_selection_persistence_and_changed_inputs(self):
        rng = np.random.default_rng(5201)
        for backend in ('llvm', 'c'):
            for kind in ('tanh', 'matmul'):
                if kind == 'tanh':
                    x = input_tensor('x', ('B', 'N'))
                    kernel = Kernel('discovered_tanh', (x * .5).tanh() + x * .125)
                    inputs = {'x': rng.uniform(-4, 4, (11, 149)).astype('f4')}
                    reference = lambda: np.tanh(inputs['x'].astype('f8') * .5) + inputs['x'] * .125
                else:
                    a, b = input_tensor('a', ('M', 'K')), input_tensor('b', ('K', 'N'))
                    kernel = Kernel('discovered_matmul', (a @ b) * .25)
                    inputs = {'a': rng.normal(size=(27, 43)).astype('f4'),
                              'b': rng.normal(size=(43, 39)).astype('f4')}
                    reference = lambda: (inputs['a'].astype('f8') @ inputs['b'].astype('f8')) * .25
                result = tune_auto(kernel, inputs, compiler=self.compiler, backend=backend,
                    target=self.target, reference=(reference().astype('f4'),), rtol=2e-5, atol=3e-6,
                    environment={'memory': 'caller-default-first-touch-unclassified'},
                    rounds=8, repetitions=4, warmups=1, max_seconds=180)
                path = self.root / f'{backend}-{kind}.json'
                result.save(path)
                self.assertEqual(load_tuning_report(path), result.report)
                self.assertTrue(result.report['confirmation']['status'] in ('complete', 'same-as-reference'))
                for v in inputs.values(): v[...] *= .5
                np.testing.assert_allclose(result.call()[0], reference(), rtol=2e-5, atol=3e-6)
                print('AUTO_SCHEDULE_PASS', backend, kind, len(result.report['candidates']),
                      result.report['selected'], flush=True)

    def test_parallel_discovery_uses_explicit_pool(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        x = input_tensor('x', (13, 137))
        kernel = Kernel('discovered_parallel', x.tanh() + x * .25)
        values = np.linspace(-3, 3, 13 * 137, dtype='f4').reshape(13, 137)[:, ::-1]
        expected = (np.tanh(values.astype('f8')) + values * .25).astype('f4')
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                result = tune_auto(kernel, {'x': values}, compiler=self.compiler, backend=backend,
                    target=self.target, pool=pool, reference=(expected,), rtol=2e-6, atol=3e-6,
                    environment={'memory': 'caller-default-first-touch-unclassified'},
                    rounds=4, repetitions=2, warmups=1, max_seconds=240)
                self.assertTrue(any(r['configuration']['schedule']['threads'] == 2 and r['status'] == 'measured'
                                    for r in result.report['candidates']))
                np.testing.assert_allclose(result.call()[0], expected, rtol=2e-6, atol=3e-6)
                result.save(self.root / f'{backend}-parallel.json')


if __name__ == '__main__': unittest.main()
