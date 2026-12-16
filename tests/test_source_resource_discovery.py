"""Arm dataflow discovery is shared by ordinary source and block-grid tuning."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, TuningConfig, input_tensor, jit, program_id
from aks.auto_schedule import _source_schedule_plan, plan_schedules
from test_auto_schedule import TARGET, offline_compiler
from test_preparation import matrix


def projection(a, b):
    return (a @ b).relu()


def grid_projection(a, b):
    return (a @ b).relu() + program_id(0).cast('f32')


class SourceResourceDiscoveryTests(unittest.TestCase):
    def test_baseline_preserved_and_arm_families_fit_normal_budget(self):
        compiler = offline_compiler()
        for backend in ('c', 'llvm'):
            for workers in (1, 4):
                kernel = matrix('f32', (65, 97, 31))
                options = dict(compiler=compiler, target=TARGET, backend=backend, threads=workers)
                original = plan_schedules(kernel, **options)
                plan = _source_schedule_plan(kernel, **options)
                self.assertEqual(plan.configurations[0], original.configurations[0])
                self.assertTrue(set(original.configurations) <= set(plan.configurations))
                self.assertEqual(len(plan.configurations), len(set(plan.configurations)))
                budget = plan.configurations[:32]
                self.assertTrue(any(c.schedule.streaming_packing for c in budget))
                self.assertTrue(any(c.schedule.streaming_packing and c.schedule.k_pipeline for c in budget))
                self.assertTrue(any(c.schedule.matrix_engine == 'sve' for c in budget))
                if workers > 1:
                    self.assertTrue(any(c.schedule.shared_packing and c.schedule.threads == workers for c in budget))
                report = plan.report
                self.assertEqual(report['automatic_portfolio']['policy'], 'reference-first-interleaved')
                self.assertEqual(report['pipeline_discovery']['candidates'], sum(
                    bool(r['configuration']['schedule'].get('k_pipeline')) for r in report['candidates']))
                self.assertFalse(report['performance_predicted'])

    def test_packed_exports_and_strict_numerical_modes(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for backend in ('c', 'llvm'):
                kernel = matrix(dtype, (19, 35, 33))
                options = dict(compiler=offline_compiler(), target=TARGET, backend=backend)
                basic = plan_schedules(kernel, **options)
                plan = _source_schedule_plan(kernel, **options)
                self.assertTrue(set(basic.configurations) <= set(plan.configurations))
                self.assertTrue(all(c.schedule.bf16_mode == 'strict' and c.schedule.math_mode == 'strict'
                                    for c in plan.configurations))
                if dtype == 'bf16':
                    self.assertEqual(plan.report, basic.report)
                else:
                    self.assertEqual({c.schedule.za_export_rows for c in plan.configurations[:16]}, {1, 2, 4})

    def test_capabilities_workspace_and_nonmatrix_paths(self):
        compiler = offline_compiler()
        for target in (TARGET, Target('aarch64-linux-gnu'),
                       Target('aarch64-linux-gnu', features=('sve',), sve_bits=256)):
            for backend in ('c', 'llvm'):
                options = dict(compiler=compiler, target=target, backend=backend, workspace_limit=0)
                plan = _source_schedule_plan(matrix('f32', (19, 35, 33)), **options)
                self.assertTrue(plan.configurations)
                for row in plan.report['candidates']:
                    if row['status'] == 'eligible':
                        self.assertEqual(row['estimate']['workspace_bytes'], 0)
                if 'sme' not in target.features:
                    self.assertFalse(any(c.schedule.matrix_engine == 'sme' for c in plan.configurations))
                kernel = Kernel('vector', input_tensor('x', (5, 17)).exp())
                self.assertEqual(_source_schedule_plan(kernel, **options).report,
                                 plan_schedules(kernel, **options).report)

    def test_source_entry_uses_portfolio_and_preserves_explicit_configuration(self):
        compiler = offline_compiler()
        a, b = np.ones((19, 33), 'f4'), np.ones((33, 35), 'f4')
        function = jit(projection, compiler=compiler, target=TARGET,
                       pool=SimpleNamespace(cpus=(0, 1), target=TARGET))
        class ReachedTuner(Exception):
            pass
        options = dict(reference=a@b, rtol=1e-5, atol=1e-5, environment={'test': 'source-discovery'})
        with patch('aks.source_tuning.tune', side_effect=ReachedTuner) as tuner:
            with self.assertRaises(ReachedTuner):
                function.tune(a, b, **options)
            discovered = tuner.call_args.args[2]
            context = tuner.call_args.kwargs['environment']['aks_source_function']['schedule_discovery']
            self.assertIn('automatic_portfolio', context)
            self.assertTrue(any(c.schedule.streaming_packing for c in discovered))
            with patch('aks.auto_schedule._source_partition_resources', side_effect=lambda plan, *args: plan):
                with self.assertRaises(ReachedTuner):
                    function.tune(a, b, **options)
            self.assertEqual(tuner.call_args.args[2], discovered)
            self.assertEqual(tuner.call_args.kwargs['environment']['aks_source_function']['schedule_discovery'], context)
            fixed = (TuningConfig(Schedule(matrix_engine='sme'), 'llvm'),)
            with self.assertRaises(ReachedTuner):
                function.tune(a, b, configurations=fixed, **options)
            self.assertEqual(tuner.call_args.args[2], fixed)
            self.assertNotIn('schedule_discovery', tuner.call_args.kwargs['environment']['aks_source_function'])
        self.assertEqual(options['environment'], {'test': 'source-discovery'})
        self.assertFalse(function._compiled)

    def test_grid_uses_serial_portfolio_and_per_program_budget(self):
        from aks.grid_tuning import discover_configurations
        compiler = offline_compiler()
        kernel = matrix('f32', (19, 35, 33))
        function = SimpleNamespace(schedule=None, backend='llvm')
        configs = discover_configurations(function, kernel, compiler, TARGET,
                                          {'workspace_limit': 1 << 20}, (4,))
        self.assertTrue(all(c.schedule.threads == 1 for c in configs))
        self.assertTrue(any(c.schedule.streaming_packing for c in configs[:32]))
        for c in configs:
            estimate = compiler.inspect(kernel, backend=c.backend, schedule=c.schedule, target=TARGET)
            self.assertLessEqual(estimate.workspace_bytes * 4, 1 << 20)
        function.schedule = Schedule()
        self.assertEqual(discover_configurations(function, kernel, compiler, TARGET,
                         {'workspace_limit': 1 << 20}, (4,)), (TuningConfig(Schedule(), 'llvm'),))

    def test_native_grid_fixture_traces_under_explicit_type_rules(self):
        from aks.grid_context import grid_scope
        function = jit(grid_projection, compiler=offline_compiler(), target=TARGET)
        with grid_scope((3,)):
            bound, _, _ = function._bind((np.ones((19, 33), 'f4'), np.ones((33, 35), 'f4')), {})
            kernel, _ = function._trace_bound(bound)
        self.assertEqual(kernel.outputs[0].dtype.value, 'f32')
        from aks.grid_tuning import discover_configurations
        configs = discover_configurations(function, kernel, function.compiler, TARGET,
                                          {'workspace_limit': 1 << 20}, (3,))
        self.assertTrue(any(c.schedule.streaming_packing and c.partition is not None for c in configs[:32]))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm source tuning')
class NativeSourceResourceTests(unittest.TestCase):
    def test_source_grid_selection_cache_replay_and_export(self):
        from aks import CpuTopology, TuningDatabase, load_function
        from aks.pool import NativePool
        from aks.runtime import Compiler
        backend = os.environ.get('AKS_RESOURCE_BACKEND', 'llvm')
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / ('source-resources-' + backend)
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root/'kernels')
        rng = np.random.default_rng(91425)
        cases = os.environ.get('AKS_RESOURCE_CASES', 'f32-source,f32-grid,i8-source,f16-source').split(',')
        self.assertTrue(cases and set(cases) <= {'f32-source', 'f32-grid', 'i8-source', 'f16-source'})
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for dtype, grid in (('f32', False), ('f32', True), ('i8', False), ('f16', False)):
                name = dtype + ('-grid' if grid else '-source')
                m, k, n = 19, 33, 35
                a, b = [rng.integers(-3, 4, s).astype({'f32':'f4', 'f16':'f2', 'i8':'i1'}[dtype])
                        for s in ((m, k), (k, n))]
                if name not in cases:
                    continue
                a = a[:, ::-1]
                b = np.asfortranarray(b)
                def reference():
                    value = np.maximum(a.astype('f8') @ b.astype('f8'), 0)
                    return value[None] + np.arange(3)[:, None, None] if grid else value
                with jit(grid_projection if grid else projection, compiler=compiler, target=pool.target,
                         backend=backend, pool=pool if dtype == 'f32' else None) as function:
                    entry = function[3] if grid else function
                    options = dict(reference=reference(), rtol=3e-5, atol=3e-5,
                        environment={'memory': 'caller-default', 'validation': name},
                        database=TuningDatabase(root/(name+'.sqlite')),
                        tuning=dict(objective='native', rounds=4, repetitions=4, warmups=1,
                                    max_candidates=32, max_seconds=600))
                    result = entry.tune(a, b, **options)
                    result.save(root/(name+'.json'))
                    measured = [r['configuration']['schedule'] for r in result.report['candidates']
                                if r['status'] == 'measured']
                    self.assertTrue(measured)
                    if dtype == 'f32':
                        self.assertTrue(any(c.get('streaming_packing') for c in measured))
                    else:
                        self.assertTrue(any(c.get('za_export_rows', 1) > 1 for c in measured))
                    with patch('aks.native_timing.NativeTimer.measure', side_effect=AssertionError('retimed cache hit')):
                        cached = entry.tune(a, b, **options)
                    self.assertTrue(cached.reused)
                    a[...] = 1
                    np.testing.assert_allclose(cached.call(), reference(), rtol=3e-5, atol=3e-5)
                    bundle = cached.call.export(root/(name+'-bundle'))
                    with patch.object(Compiler, 'build', side_effect=AssertionError('compiled on reload')):
                        with load_function(bundle) as loaded:
                            np.testing.assert_allclose(loaded(a, b), reference(), rtol=3e-5, atol=3e-5)
                    print('SOURCE_RESOURCE_PASS', backend, name, flush=True)


if __name__ == '__main__':
    unittest.main()
