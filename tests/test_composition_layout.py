"""Private layout propagation across stages, independent of public tensor ABI."""

from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, TuningConfig, input_tensor, plan_composition, tune_auto
from aks.composition import ExpressionPartition, _prepare_composition_buffers
from aks.composition_layout import _column_export_candidates, _column_major_candidates, _source_axis
from aks.composition_preparation import _inspect_composition_preparations
from aks.tuning import _composition_plan
from test_auto_schedule import TARGET, offline_compiler
from test_composition import samples
import test_composition


def expression():
    a, b, c = input_tensor('a', (17, 19)), input_tensor('b', (19, 23)), input_tensor('c', (23, 11))
    return Kernel('layout_chain', (a @ b) @ c)


def config(layouts=(), shared=False, backend='llvm'):
    return TuningConfig(Schedule(matrix_engine='sme'), backend,
        ExpressionPartition(Schedule(matrix_engine='sve', tile=(1, 32, 1)),
                            reuse_preparations=shared, column_major=layouts))


class LayoutPlanningTests(unittest.TestCase):
    def plan(self, kernel, configuration=None):
        return _composition_plan(configuration or config(), offline_compiler(), kernel, TARGET,
                                 SimpleNamespace(cpus=(0, 1)))

    def test_record_roundtrip_and_invalid_indices(self):
        for shared in (False, True):
            for layouts in ((), (2, 5)):
                choice = config(layouts, shared)
                record = json.loads(json.dumps(choice.to_dict()))
                self.assertEqual(TuningConfig.from_dict(record), choice)
                self.assertEqual(record['partition']['version'], 3 if layouts else (2 if shared else 1))
        for bad in ((True,), (-1,), (2, 1), (2, 2), (1.0,), '1'):
            with self.assertRaises(ValueError):
                config(bad)
        for key, value in (('column_major', []), ('reuse_preparations', 1), ('version', 3.0)):
            record = config((2,)).to_dict()
            record['partition'][key] = value
            with self.assertRaises(ValueError):
                TuningConfig.from_dict(record)

    def test_discovery_uses_consumer_axis_and_preserves_public_output(self):
        kernel = expression()
        for backend in ('c', 'llvm'):
            ordinary = self.plan(kernel, config(backend=backend))
            with patch('numpy.empty', side_effect=AssertionError('allocated tensor')):
                nodes = _column_major_candidates(ordinary)
                changed = self.plan(kernel, config(nodes, backend=backend))
            self.assertEqual(nodes, ordinary.intermediate_ids)
            self.assertEqual(changed.intermediate_layout, ordinary.intermediate_layout)
            self.assertEqual(changed.stages[0].schedule.output_layout, 'strided')
            self.assertEqual(changed.stages[-1].schedule.output_layout, 'contiguous')
            self.assertEqual(changed.column_major, nodes)

    def test_actual_strides_match_metadata_and_bounds(self):
        kernel = expression()
        ordinary = self.plan(kernel)
        plan = self.plan(kernel, config(_column_major_candidates(ordinary)))
        inputs = samples(kernel)
        arrays, destinations, scratch, outputs, storage = _prepare_composition_buffers(plan, inputs, None, None)
        i = plan.column_major[0]
        offset = dict(zip(plan.intermediate_ids, plan.intermediate_layout[0]))[i]
        view = plan.intermediate_view(i, offset)
        self.assertEqual(destinations[0][0].strides, view.strides)
        self.assertTrue(destinations[0][0].flags.f_contiguous)
        self.assertTrue(outputs[0].flags.c_contiguous)
        self.assertEqual(view.bounds(), (offset, offset + destinations[0][0].nbytes))
        self.assertIs(next(a for a in arrays[1].values() if a.shape == view.shape), destinations[0][0])
        with patch.object(type(plan), 'intermediate_view', autospec=True, side_effect=type(plan).intermediate_view) as observed:
            _inspect_composition_preparations(plan, inputs)
        self.assertTrue(observed.called)

    def test_views_resolve_exact_steps(self):
        x = input_tensor('x', (7, 9))
        self.assertEqual(_source_axis(x.T, 1), ('x', 0, 1))
        self.assertEqual(_source_axis(x[::-1, :].T, 1), ('x', 0, -1))
        self.assertEqual(_source_axis(x[::2, :], 0), ('x', 0, 2))
        self.assertIsNone(_source_axis(x + 1, 0))

    def test_automatic_layout_requires_native_column_export(self):
        ordinary = self.plan(expression())
        self.assertEqual(_column_export_candidates(ordinary), ordinary.intermediate_ids)
        x, a = input_tensor('x', (17, 19)), input_tensor('a', (19, 23))
        pointwise = self.plan(Kernel('pointwise_producer', (x + 1) @ a))
        self.assertEqual(len(pointwise.stages), 1)
        self.assertEqual(_column_major_candidates(pointwise), ())
        with patch('aks.sme_operand_fusion.computed_operand', return_value=False):
            pointwise = self.plan(Kernel('pointwise_producer', (x + 1) @ a))
        self.assertTrue(_column_major_candidates(pointwise))
        self.assertEqual(_column_export_candidates(pointwise), pointwise.intermediate_ids)
        self.assertEqual(_column_export_candidates(pointwise, samples(pointwise.kernel)), ())

    def test_fused_producer_is_discovered_without_an_extra_option(self):
        x, a = input_tensor('x', (17, 19)), input_tensor('a', (19, 23))
        b, bias = input_tensor('b', (23, 11)), input_tensor('bias', (23,))
        plan = self.plan(Kernel('fused_producer', ((x @ a) + bias) @ b))
        self.assertTrue(_column_export_candidates(plan))
        self.assertEqual(_column_export_candidates(plan), _column_major_candidates(plan))

    def test_direct_fanout_does_not_promise_reusable_preparation(self):
        from aks.tuning import _build_candidate
        x, a = input_tensor('x', (17, 19)), input_tensor('a', (19, 23))
        b, c = input_tensor('b', (23, 11)), input_tensor('c', (23, 13))
        y = x @ a
        kernel = Kernel('direct_fanout', (y @ b, y @ c))
        ordinary = self.plan(kernel)
        choice = config(_column_major_candidates(ordinary), shared=True)
        plan = self.plan(kernel, choice)
        values = {name: array[..., ::-1] for name, array in samples(kernel).items()}
        ordinary_preflight = _inspect_composition_preparations(plan, values)
        self.assertEqual(ordinary_preflight.saved_preparation_executions, 0)
        early = _inspect_composition_preparations(plan, values, hoist_single=True)
        self.assertEqual(early.saved_preparation_executions, 0)
        self.assertGreater(early.layout.early_preparation_executions, 0)
        class ReachedBuild(Exception):
            pass
        with patch('subprocess.run', side_effect=AssertionError('unexpected compile')):
            with patch('aks.composition.CompositionPlan.build', side_effect=ReachedBuild), \
                    self.assertRaises(ReachedBuild):
                _build_candidate(choice, offline_compiler(), kernel, TARGET,
                                 SimpleNamespace(cpus=(0, 1)), values)
            with patch('aks.composition_preparation._inspect_composition_preparations',
                       return_value=ordinary_preflight), \
                    self.assertRaisesRegex(NotImplementedError, 'no reusable or early operand preparations'):
                _build_candidate(choice, offline_compiler(), kernel, TARGET,
                                 SimpleNamespace(cpus=(0, 1)), values)

    def test_reject_public_input_unknown_and_mixed_producers(self):
        kernel = expression()
        plan = self.plan(kernel)
        for node in (0, plan.output_ids[0], 99999):
            with self.assertRaisesRegex(ValueError, 'private intermediate'):
                self.plan(kernel, config((node,)))
        a, b, c = input_tensor('a', (7, 9)), input_tensor('b', (9, 5)), input_tensor('c', (5, 3))
        product = a @ b
        mixed = Kernel('mixed', (product + 1, product @ c))
        plan = self.plan(mixed)
        self.assertEqual(_column_major_candidates(plan), ())
        with self.assertRaisesRegex(ValueError, 'public outputs'):
            self.plan(mixed, config(plan.intermediate_ids))

    def test_automatic_search_retains_baseline_without_a_user_switch(self):
        kernel = expression()
        inputs = samples(kernel)
        with patch('aks.auto_schedule.tune', return_value='result') as tuner:
            tune_auto(kernel, inputs, compiler=offline_compiler(), target=TARGET,
                pool=SimpleNamespace(cpus=(0, 1)), reference=kernel.interpret(**inputs),
                rtol=1e-5, atol=1e-6, environment={'test': 'layouts'})
        choices = [c for c in tuner.call_args.args[2] if c.partition is not None]
        self.assertTrue(any(c.partition.column_major for c in choices))
        self.assertTrue(any(not c.partition.column_major for c in choices))
        self.assertLessEqual(len(choices), 12)


class LayoutReplayTests(unittest.TestCase):
    def test_tuning_report_restore_and_cache_preserve_layout(self):
        import test_composition_tuning
        from aks import restore_tuning, TuningDatabase, tune_cached
        fixture = test_composition_tuning.PartitionTuningTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.kernel = expression()
        fixture.arrays = samples(fixture.kernel)
        fixture.options['reference'] = fixture.kernel.interpret(**fixture.arrays)
        baseline = _composition_plan(config(), fixture.compiler, fixture.kernel, TARGET, fixture.pool)
        choice = config(_column_major_candidates(baseline))
        fixture.configs = (choice,)
        result = fixture.run_tune()
        report = Path(fixture.temp.name)/'layout.json'
        result.save(report)
        restore_options = {k: v for k, v in fixture.options.items()
                           if k not in ('rounds', 'repetitions', 'warmups', 'preflight')}
        restored = restore_tuning(report, fixture.kernel, fixture.arrays, fixture.configs, **restore_options)
        for actual, expected in zip(restored.call(), fixture.kernel.interpret(**fixture.arrays)):
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
        self.assertEqual(restored.configuration, choice)
        database = TuningDatabase(Path(fixture.temp.name)/'database.sqlite3')
        for _ in range(2):
            cached = tune_cached(fixture.kernel, fixture.arrays, fixture.configs,
                                 database=database, **fixture.options)
            self.assertEqual(cached.configuration, choice)

    def test_reference_callbacks_keep_live_inputs_and_layout(self):
        fixture = test_composition.CompositionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        kernel = expression()
        for backend in ('llvm', 'c'):
            fixture.fixture.fixture.dispatches.clear()
            baseline = fixture.plan(kernel, backend=backend)
            plan, _, prepared = fixture.check(kernel, backend=backend,
                                             column_major=_column_major_candidates(baseline))
            self.assertTrue(plan.column_major)
            self.assertTrue(prepared.outputs[0].flags.c_contiguous)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeLayoutTests(unittest.TestCase):
    def test_layout_replay_fanout_guards_and_export(self):
        from aks import CpuTopology, ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.tuning import _build_candidate
        compiler = Compiler()
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'composition-layout'
        root.mkdir(parents=True, exist_ok=False)
        rows = []
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            x, a = input_tensor('x', (17, 19)), input_tensor('a', (19, 23))
            b, c = input_tensor('b', (23, 11)), input_tensor('c', (23, 13))
            y = x @ a
            kernels = (expression(), Kernel('fanout', (y @ b, y @ c)),
                       Kernel('shared_fanout', (y @ b, y @ c, x @ input_tensor('d', (19, 7)))),
                       Kernel('fused_bias', (y + input_tensor('bias', (23,))) @ b),
                       Kernel('fused_residual', (y + input_tensor('residual', (17, 23))) @ b),
                       Kernel('views', y[::-1, :] @ b),
                       Kernel('pointwise', (x + 1) @ a),
                       Kernel('chain', ((y @ b) @ input_tensor('d', (11, 7))) @ input_tensor('e', (7, 5))))
            for backend in ('c', 'llvm'):
                for kernel in kernels:
                    ordinary = _composition_plan(config(backend=backend), compiler, kernel, pool.target, pool)
                    layouts = _column_major_candidates(ordinary)
                    if kernel.name == 'views':
                        self.assertFalse(layouts)
                        continue
                    if kernel.name == 'pointwise':
                        # Operand fusion now removes this intermediate. Still
                        # replay/export the actual default path below instead
                        # of requiring an obsolete materialized layout.
                        self.assertEqual(len(ordinary.stages), 1)
                        self.assertFalse(layouts)
                    else:
                        self.assertTrue(layouts)
                    # Column y has no reusable pack; only the extra x consumer
                    # leaves real shared preparation after layout elimination.
                    for shared in ((False, True) if kernel.name == 'shared_fanout' else (False,)):
                        choice = config(layouts, shared=shared, backend=backend)
                        values = {name: array[..., ::-1] for name, array in samples(kernel).items()}
                        if shared:
                            plan = _composition_plan(choice, compiler, kernel, pool.target, pool)
                            self.assertGreater(_inspect_composition_preparations(plan, values).saved_preparation_executions, 0)
                        compiled = _build_candidate(choice, compiler, kernel, pool.target, pool, values)
                        guard = np.full((compiled.workspace_bytes+7)//8+16, 0xA5A5A5A5A5A5A5A5, 'u8').view('u1')
                        workspace = guard[64:64+compiled.workspace_bytes]
                        call = compiled.prepare(**values, workspace=workspace, buffer_checks='native', dispatch='native')
                        for step in range(3):
                            if step:
                                for value in values.values(): value *= .5
                            for actual, expected in zip(call(), kernel.interpret(**values)):
                                np.testing.assert_allclose(actual, expected, rtol=5e-4, atol=5e-4)
                            self.assertTrue(np.all(guard[:64] == 0xA5))
                            self.assertTrue(np.all(guard[64+compiled.workspace_bytes:] == 0xA5))
                        bindings = dict(values, **{'out'+str(i): out for i, out in enumerate(call.outputs)})
                        directory = root/(backend+'-'+kernel.name+'-'+str(shared))
                        export_program(call.graph, directory, bindings=bindings)
                        bundle = ProgramBundle(directory)
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                            with bundle.prepare(bindings, pool=pool) as restored:
                                restored()
                                for i, expected in enumerate(kernel.interpret(**values)):
                                    np.testing.assert_allclose(bindings['out'+str(i)], expected, rtol=5e-4, atol=5e-4)
                        rows.append(dict(backend=backend, kernel=kernel.name, shared=shared,
                                         column_major=layouts, replays=3, export_reload=True))
        (root/'results.json').write_text(json.dumps(rows, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    unittest.main()
