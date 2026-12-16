"""Whole-program selection, independent scratch and exact-context restoration."""

import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import ConfirmationPolicy, ProgramTuningDatabase, load_program_tuning_report
from examples.reference_attention import plan_attention, tune_attention
from aks.program_tuning import validate_program_report
import test_attention


class FakeTimer:
    evidence = dict(path='unit-test-timer', sha256='0'*64, abi=1, clock='CLOCK_MONOTONIC_RAW')
    measured = []

    def __init__(self, compiler): pass

    def measure(self, call, repetitions):
        for _ in range(repetitions): call()
        fused = any('score_normalize' in e.kernel.name for e in call.graph._executables)
        self.measured.append(fused)
        return 10. if fused else 20.


class ProgramTuningTests(unittest.TestCase):
    def setUp(self):
        fixture = test_attention.AttentionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.compiler, self.pool = fixture, fixture.compiler, fixture.pool
        self.addCleanup(patch.stopall)
        patch('aks.program_tuning._check_context').start()
        patch('aks.native_timing.NativeTimer', FakeTimer).start()
        patch('aks.program_tuning._binaries', return_value=[dict(path='unit-test-kernel', sha256='1'*64)]).start()
        from examples.reference_attention.attention import CompiledAttention
        original_prepare = CompiledAttention.prepare
        def portable_prepare(executable, *args, **kwargs):
            kwargs.update(buffer_checks='python', dispatch='ctypes')
            return original_prepare(executable, *args, **kwargs)
        patch.object(CompiledAttention, 'prepare', portable_prepare).start()
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.shapes = ((5, 3), (9, 3), (9, 2))
        self.values = test_attention.arrays(self.shapes)
        self.mask = np.ones((5, 9), bool)
        self.mask[0] = False
        self.plan = fixture.plan(self.shapes, tile=(3, 4), masked=True, causal=True)
        self.outputs = (np.full(self.plan.output_shape, 917, 'f4'), np.full(self.plan.lse_shape, 917, 'f4'))
        FakeTimer.measured = []

    def run_search(self, **overrides):
        options = dict(compiler=self.compiler, pool=self.pool, reference=self.reference(), mask=self.mask,
                       rtol=4e-4, atol=4e-5, environment={'memory': 'unit-test'}, outputs=self.outputs,
                       rounds=2, repetitions=1, warmups=0, max_seconds=120,
                       policy=ConfirmationPolicy(reference_index=0, rounds=32))
        options.update(overrides)
        with np.errstate(all='ignore'):
            return tune_attention(self.plan, *self.values, **options)

    def reference(self):
        return test_attention.reference(*self.values, self.plan.scale, self.mask, True)

    def test_selection_disjoint_workspace_outputs_and_replay(self):
        result = self.run_search()
        self.assertEqual(result.report['selected'], 1)
        self.assertTrue(result.report['confirmation']['summary']['accepted'])
        self.assertEqual(result.report['retained_workspace_bytes'], sum(
            (v['workspace_bytes']+7)//8*8 for v in result.report['request']['variants']))
        for output in self.outputs: np.testing.assert_array_equal(output, 917)
        self.values[0][...] *= .5
        with np.errstate(all='ignore'): actual = result.call()
        for a, b in zip(actual, self.reference()):
            np.testing.assert_allclose(a, b, rtol=4e-4, atol=4e-5)
        path = self.root/'report.json'
        result.save(path)
        self.assertEqual(load_program_tuning_report(path), result.report)
        self.assertTrue(FakeTimer.measured and any(FakeTimer.measured) and not all(FakeTimer.measured))

    def test_cached_winner_has_no_timer_and_rechecks_changed_inputs(self):
        db = ProgramTuningDatabase(self.root/'policies.sqlite3')
        original = self.run_search(database=db)
        self.values[0][...] *= .25
        self.mask[1] = False
        with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('cache hit timed')):
            restored = self.run_search(database=db)
        self.assertTrue(restored.reused)
        self.assertEqual(restored.cache_key, original.cache_key)
        self.assertEqual(restored.report, original.report)
        with np.errstate(all='ignore'): result = restored.call()
        for a, b in zip(result, self.reference()): np.testing.assert_allclose(a, b, rtol=4e-4, atol=4e-5)
        self.assertEqual(len(db.history(original.cache_key)), 1)

    def test_current_numerics_and_cached_corruption_do_not_trigger_search(self):
        db = ProgramTuningDatabase(self.root/'policies.sqlite3')
        original = self.run_search(database=db)
        references = self.reference()
        references[0][1, 0] += 1
        with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('retimed')):
            with self.assertRaises(AssertionError): self.run_search(database=db, reference=references)
        for output in self.outputs: np.testing.assert_array_equal(output, 917)
        with db._connection() as connection:
            connection.execute('UPDATE reports SET report=? WHERE digest=?', ('{}', original.cache_digest))
        with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('retimed')):
            with self.assertRaises(ValueError): self.run_search(database=db)

    def test_budgets_and_default_reference_remain_explicit(self):
        result = self.run_search(workspace_limit=self.plan.workspace_bytes)
        self.assertEqual(result.report['selected'], 0)
        self.assertEqual(result.report['candidates'][1]['status'], 'workspace-skipped')
        with self.assertRaises(RuntimeError): self.run_search(workspace_limit=0)
        with self.assertRaises(ValueError): self.run_search(snapshot_limit=0)
        with self.assertRaises(ValueError): self.run_search(rounds=True)
        with self.assertRaises(ValueError): self.run_search(max_seconds=float('nan'))

    def test_report_recomputes_samples_selection_confirmation_and_identity(self):
        report = self.run_search().report
        edits = [lambda r: r.update(selected=0),
                 lambda r: r.update(retained_workspace_bytes=0),
                 lambda r: r['candidates'][0].update(median_ns=99),
                 lambda r: r['candidates'][0]['samples_ns'].__setitem__(0, float('nan')),
                 lambda r: r['order'].__setitem__(0, [1, 0]),
                 lambda r: r['confirmation']['summary'].update(accepted=False),
                 lambda r: r['request']['variants'][0].update(workspace_bytes=0)]
        for edit in edits:
            bad = copy.deepcopy(report)
            edit(bad)
            with self.assertRaises(ValueError): validate_program_report(bad)

    def test_failure_restores_output_contents_and_does_not_publish(self):
        db = ProgramTuningDatabase(self.root/'policies.sqlite3')
        def fail(*args):
            for output in self.outputs: output[...] = 3
            raise RuntimeError('timer failed')
        with patch.object(FakeTimer, 'measure', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'timer failed'): self.run_search(database=db)
        for output in self.outputs: np.testing.assert_array_equal(output, 917)
        with db._connection() as connection:
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM policies').fetchone()[0], 0)

    def test_aliases_nan_references_and_bad_modes_are_rejected(self):
        with self.assertRaises(ValueError): self.run_search(outputs=(self.values[0][:, :2], self.outputs[1]))
        refs = self.reference()
        refs[0][0, 0] = np.nan
        with self.assertRaises(ValueError): self.run_search(reference=refs)
        with self.assertRaises(ValueError): self.run_search(execution='regions')
        with self.assertRaises(ValueError): self.run_search(mask=None)

    def test_cache_key_distinguishes_execution_and_expert_schedule(self):
        db = ProgramTuningDatabase(self.root/'policies.sqlite3')
        original = self.run_search(database=db)
        loop = self.run_search(database=db, execution='loop')
        self.assertNotEqual(loop.cache_key, original.cache_key)
        self.assertFalse(loop.reused)

    def test_bfloat_program_definition_serializes_dtype_names(self):
        from dataclasses import replace
        import json
        from aks import DType, bfloat16_dtype
        from examples.reference_attention.attention_tuning import _AttentionProgram
        try:
            dtype = bfloat16_dtype()
        except ImportError:
            self.skipTest('optional bfloat16 dependency is unavailable')
        plan = replace(self.plan, dtype=DType.BF16)
        program = _AttentionProgram(plan, 'graph', (), self.mask.shape)
        definition = json.loads(json.dumps(program.to_dict()))
        self.assertEqual([spec[2] for spec in definition['inputs']],
                         ['bfloat16', 'bfloat16', 'bfloat16', 'bool'])
        self.assertEqual(np.dtype(program.input_specs[0][2]), dtype)
        original = _AttentionProgram(self.plan, 'graph', (), self.mask.shape).to_dict()
        self.assertNotEqual(definition['dtype'], original['dtype'])

    def test_confirmation_rejects_unconfirmed_candidate(self):
        result = self.run_search(policy=ConfirmationPolicy(reference_index=0, rounds=32, min_speedup=3))
        self.assertEqual(result.report['confirmation']['candidate_index'], 1)
        self.assertFalse(result.report['confirmation']['summary']['accepted'])
        self.assertEqual(result.report['selected'], 0)

    def test_context_mutation_aborts_without_publication(self):
        db = ProgramTuningDatabase(self.root/'policies.sqlite3')
        original = FakeTimer.measure
        def changed(timer, call, repetitions):
            value = original(timer, call, repetitions)
            self.compiler.identity = dict(self.compiler.identity, version='changed')
            return value
        with patch.object(FakeTimer, 'measure', changed):
            with self.assertRaisesRegex(RuntimeError, 'contracts'):
                self.run_search(database=db)
        for output in self.outputs: np.testing.assert_array_equal(output, 917)
        with db._connection() as connection:
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM policies').fetchone()[0], 0)

    def test_half_precision_candidates_and_empty_keys(self):
        for shapes, dtype in ((self.shapes, 'f16'), (((5, 3), (0, 3), (0, 2)), 'f32')):
            self.shapes = shapes
            self.values = test_attention.arrays(shapes, 'f2' if dtype == 'f16' else 'f4')
            self.mask = np.ones((shapes[0][0], shapes[1][0]), bool)
            self.plan = self.fixture.plan(shapes, tile=(3, 4), masked=True, causal=True, dtype=dtype)
            self.outputs = (np.full(self.plan.output_shape, 917, 'f4'), np.full(self.plan.lse_shape, 917, 'f4'))
            result = self.run_search()
            self.assertEqual(len(result.report['candidates']), 2 if dtype == 'f16' else 1)
            self.assertEqual(result.report['selected'], 1 if dtype == 'f16' else 0)

    def test_automatic_geometry_candidates_budget_and_expert_cache_identity(self):
        self.shapes = ((5, 3), (65, 3), (65, 2))
        self.values = test_attention.arrays(self.shapes)
        self.mask = np.ones((5, 65), bool)
        self.plan = self.fixture.plan(self.shapes, tile=(3, 64), masked=True, causal=True)
        automatic_plan = self.plan
        db = ProgramTuningDatabase(self.root/'geometry.sqlite3')
        result = self.run_search(database=db)
        self.assertEqual(len(result.report['candidates']), 3)
        definitions = result.report['request']['variants']
        self.assertEqual(len({str(v['definition']) for v in definitions}), 3)
        limited = self.run_search(workspace_limit=self.plan.workspace_bytes)
        self.assertEqual(limited.report['selected'], 0)
        self.assertEqual([r['status'] for r in limited.report['candidates'][1:]],
                         ['workspace-skipped', 'workspace-skipped'])
        self.plan = self.fixture.plan(self.shapes, tile=(3, 64), masked=True, causal=True,
                                     matrix_schedule=automatic_plan._default_score_schedule)
        explicit = self.run_search(database=db)
        self.assertEqual(len(explicit.report['candidates']), 2)
        self.assertNotEqual(explicit.cache_key, result.cache_key)
        self.plan = automatic_plan
        with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('cache hit timed')):
            self.assertTrue(self.run_search(database=db).reused)

    def test_concurrent_publication_restores_first_policy(self):
        db = ProgramTuningDatabase(self.root/'policies.sqlite3')
        prior = self.run_search()
        saved_publish = db.publish
        def competing(report):
            saved_publish(prior.report)
            return saved_publish(report)
        with patch.object(db, 'publish', side_effect=competing):
            current = self.run_search(database=db)
        self.assertTrue(current.reused)
        self.assertEqual(current.report, prior.report)
        self.assertEqual(len(db.history(current.cache_key)), 2)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeProgramTuningTests(unittest.TestCase):
    def test_empty_programs_have_runtime_identity(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for shapes in (((0, 3), (7, 3), (7, 2)), ((3, 3), (0, 3), (0, 2))):
                values = test_attention.arrays(shapes)
                plan = plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2)
                result = tune_attention(plan, *values, compiler=compiler, pool=pool,
                    reference=test_attention.reference(*values, plan.scale), rtol=1e-5, atol=1e-5,
                    environment={'memory': 'default-first-touch'}, rounds=2, repetitions=1, warmups=0)
                self.assertEqual(result.report['selected'], 0)
                self.assertTrue(result.report['candidates'][0]['binaries'])
                print('EMPTY_PROGRAM_TUNING_PASS', shapes, flush=True)

    def test_complete_attention_selection_cache_replay_and_both_backends(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'program-tuning'
        root.mkdir(parents=True, exist_ok=True)
        compiler = Compiler()
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                shapes = ((33, 17), (65, 17), (65, 13))
                values = tuple(a[..., ::-1] for a in test_attention.arrays(shapes))
                mask = np.ones((33, 65), bool)[:, ::-1]
                mask[0] = False
                plan = plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2,
                    backend=backend, tile=(16, 32), causal=True, masked=True, parallelism='regions')
                db = ProgramTuningDatabase(root/(backend+'.sqlite3'))
                options = dict(compiler=compiler, pool=pool, mask=mask, rtol=8e-4, atol=8e-5,
                    environment={'memory': 'default-first-touch'}, database=db, rounds=4, repetitions=8,
                    warmups=1, policy=ConfirmationPolicy(reference_index=0, rounds=32), max_seconds=600)
                outputs = (np.full(plan.output_shape, 1234, 'f4')[..., ::-1],
                           np.full(plan.lse_shape, 1234, 'f4')[..., ::-1])
                reference = lambda: test_attention.reference(*values, plan.scale, mask, True)
                result = tune_attention(plan, *values, reference=reference(), outputs=outputs, **options)
                for output in outputs: np.testing.assert_array_equal(output, 1234)
                result.save(root/(backend+'.json'))
                self.assertEqual(load_program_tuning_report(root/(backend+'.json')), result.report)
                values[0][...] *= .5
                mask[1] = False
                with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('cache hit retimed')):
                    hit = tune_attention(plan, *values, reference=reference(), outputs=outputs, **options)
                self.assertTrue(hit.reused)
                for actual, expected in zip(hit.call(), reference()):
                    np.testing.assert_allclose(actual, expected, rtol=8e-4, atol=8e-5)
                print('PROGRAM_TUNING_PASS', backend, result.report['selected'], result.report['confirmation'], flush=True)


if __name__ == '__main__': unittest.main()
