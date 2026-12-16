"""Closed multi-output regions and ABI-proved direct candidate normalization."""

from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, nn, plan_composition, plan_schedules, tune_auto
from aks.auto_schedule import _composition_alternatives
from aks.runtime import Compiler
from test_auto_schedule import TARGET, offline_compiler
from test_composition import samples
import test_composition


def row_outputs(m=7, n=19, k=13, *, outside=False):
    a, b = input_tensor('a', (m, k)), input_tensor('b', (k, n))
    score = (a @ b)*.125 + input_tensor('bias', (n,))
    if outside:
        return Kernel('row_with_outside_reader', (nn.softmax(score), score.sum(0)))
    return Kernel('row_multi_outputs', (score.max(1), nn.softmax(score), score.sum(1), score))


class RegionPlanningTests(unittest.TestCase):
    def setUp(self):
        fixture = test_composition.CompositionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.compiler, self.pool = fixture, fixture.compiler, fixture.pool

    def test_multiple_roots_fuse_with_original_output_order(self):
        kernel = row_outputs()
        for backend in ('llvm', 'c'):
            self.fixture.fixture.fixture.dispatches.clear()
            plan, _, _ = self.fixture.check(kernel, backend=backend)
            self.assertEqual(len(plan.stages), 1)
            self.assertEqual(plan.stages[0].outputs, plan.output_ids)
            self.assertEqual(plan.intermediate_ids, ())
            self.assertEqual(plan.direct_schedule, plan.stages[0].schedule)
            self.assertEqual(sum(n.op == 'matmul' for n in plan.stages[0].kernel.nodes), 1)

    def test_external_cross_row_reader_keeps_live_intermediate(self):
        kernel = row_outputs(outside=True)
        plan, _, _ = self.fixture.check(kernel)
        self.assertEqual(len(plan.stages), 2)
        self.assertEqual(len(plan.intermediate_ids), 1)
        intermediate = plan.kernel.nodes[plan.intermediate_ids[0]]
        self.assertEqual(intermediate.shape, (7, 19))
        self.assertEqual(len(plan.stages[0].outputs), 2)
        self.assertTrue(any(n.op == 'sum' and n.attr('axis') == 0 for n in plan.stages[1].kernel.nodes))
        self.assertFalse(any(n.op == 'matmul' for n in plan.stages[1].kernel.nodes))
        self.assertIsNone(plan.direct_schedule)

    def test_direct_proof_checks_dataflow_mappings_and_output_order(self):
        plan = self.fixture.plan(row_outputs())
        stage = plan.stages[0]
        self.assertIsNotNone(plan.direct_schedule)
        name, index = stage.inputs[0]
        broken_input = ((name, index+1), *stage.inputs[1:])
        broken_outputs = tuple(reversed(stage.outputs))
        broken_graph = Kernel(stage.kernel.name, (*stage.kernel.outputs[:-1], stage.kernel.outputs[-1]+1))
        for bad in (replace(stage, inputs=broken_input), replace(stage, outputs=broken_outputs),
                    replace(stage, kernel=broken_graph), replace(stage, inputs=stage.inputs+stage.inputs[:1])):
            self.assertIsNone(replace(plan, stages=(bad,)).direct_schedule)
        duplicate = Kernel('duplicate', (plan.kernel.outputs[0],)*2)
        self.assertIsNone(self.fixture.plan(duplicate).direct_schedule)

    def test_normalization_reuses_direct_and_does_not_add_graph_wrapper(self):
        kernel = row_outputs()
        for backend in ('llvm', 'c'):
            for space in ('basic', 'resource-aware'):
                base = plan_schedules(kernel, compiler=self.compiler, target=TARGET, backend=backend,
                                      search_space=space)
                with patch('subprocess.run', side_effect=AssertionError('planner executed')):
                    plan = _composition_alternatives(base, kernel, self.compiler, TARGET, self.pool)
                self.assertTrue(plan.report['expression_partitions']['direct_rewrites'])
                self.assertTrue(all(c.partition.materialize for c in plan.configurations if c.partition is not None))
                self.assertEqual(len(set(plan.configurations)), len(plan.configurations))
                self.assertEqual(plan.configurations[0], base.configurations[0])
                for row in plan.report['expression_partitions']['direct_rewrites']:
                    self.assertIn(row['action'], ('reuse-direct', 'add-direct'))
                    self.assertIn(row['direct'], [c.to_dict() for c in plan.configurations])

    def test_matrix_boundaries_remain_explicit_and_budgeted(self):
        from aks.transforms import common_subexpressions
        kernel = common_subexpressions(row_outputs())
        cut = tuple(i for i, n in enumerate(kernel.nodes) if n.op == 'matmul')
        plain = self.fixture.plan(kernel)
        separated = self.fixture.plan(kernel, materialize=cut)
        self.assertEqual(len(plain.stages), 1)
        self.assertEqual(len(separated.stages), 2)
        self.assertGreater(separated.workspace_bytes, plain.workspace_bytes)
        self.assertIsNone(separated.direct_schedule)

    def test_large_rows_and_computed_operands_keep_legal_stages(self):
        for kernel in (row_outputs(n=129),
                       Kernel('computed_operand', nn.softmax((input_tensor('a', (7, 13))+1)
                                                            @ input_tensor('b', (13, 19))))):
            self.fixture.fixture.fixture.dispatches.clear()
            plan, _, _ = self.fixture.check(kernel)
            self.assertEqual(len(plan.stages), 1)
            self.assertEqual(plan.direct_schedule, plan.stages[0].schedule)
            self.assertEqual(plan.intermediate_ids, ())
            self.assertEqual(plan.stages[0].outputs, plan.output_ids)
            self.assertEqual(sum(n.op == 'matmul' for s in plan.stages for n in s.kernel.nodes), 1)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm execution')
class NativeRegionTests(unittest.TestCase):
    def test_normalized_auto_candidates_cache_and_replay(self):
        from aks import CpuTopology, TuningDatabase, load_tuning_report
        from aks.pool import NativePool
        from aks.tuning_resources import PreflightPolicy
        from aks.tuning_selection import ConfirmationPolicy
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'region-tuning'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root/'kernels')
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    kernel = row_outputs(m=64, n=64, k=64)
                    arrays = samples(kernel)
                    def reference():
                        scores = arrays['a'].astype('f8') @ arrays['b'].astype('f8')*.125 + arrays['bias']
                        probability = np.exp(scores-scores.max(1, keepdims=True))
                        probability /= probability.sum(1, keepdims=True)
                        return scores.max(1), probability, scores.sum(1), scores
                    options = dict(compiler=compiler, backend=backend, target=pool.target, pool=pool,
                        reference=reference(), rtol=5e-5, atol=2e-5, environment={'memory': 'default-first-touch'},
                        rounds=8, repetitions=16, warmups=1, max_candidates=4, max_seconds=600,
                        objective='native', preflight=PreflightPolicy(), policy=ConfirmationPolicy(reference_index=0, rounds=32))
                    db = TuningDatabase(root/(backend+'.sqlite3'))
                    result = tune_auto(kernel, arrays, database=db, **options)
                    result.save(root/(backend+'.json'))
                    self.assertEqual(load_tuning_report(root/(backend+'.json')), result.report)
                    discovery = result.report['context']['environment']['aks_schedule_discovery']
                    rewrites = discovery['expression_partitions']['direct_rewrites']
                    self.assertTrue(rewrites)
                    rows = result.report['candidates']
                    self.assertTrue(all(r['stages'] > 1 for r in discovery['candidates']
                                        if r['status'] == 'eligible' and 'partition' in r['configuration']))
                    self.assertTrue(any(r['status'] == 'measured' and 'partition' in r['configuration'] for r in rows))
                    with patch('aks.native_timing.NativeTimer.measure', side_effect=AssertionError('retimed cache hit')):
                        cached = tune_auto(kernel, arrays, database=db, **options)
                    self.assertTrue(cached.reused)
                    arrays['bias'][...] *= .5
                    for actual, ref in zip(cached.call(), reference()):
                        np.testing.assert_allclose(actual, ref, rtol=5e-5, atol=2e-5)
                    print('REGION_AUTO_TUNING_PASS', backend, result.report['selected'], flush=True)

    def test_multioutput_and_live_boundary_replay(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary))/'composition-regions'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root/'kernels')
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    for outside in (False, True):
                        for k in (0, 13):
                            kernel = row_outputs(k=k, outside=outside)
                            arrays = samples(kernel)
                            arrays['a'] = arrays['a'][:, ::-1]
                            plan = plan_composition(kernel, compiler=compiler, target=pool.target,
                                                    backend=backend, workers=2)
                            outputs = tuple(np.empty((*n.shape[:-1], n.shape[-1]*2), 'f4')[..., ::-2]
                                            for n in kernel.outputs)
                            program = plan.build(compiler, pool=pool).prepare(**arrays, outputs=outputs,
                                buffer_checks='native', dispatch='native')
                            for iteration in range(2):
                                scores = arrays['a'].astype('f8') @ arrays['b'].astype('f8')*.125 + arrays['bias']
                                weights = np.exp(scores-scores.max(1, keepdims=True))
                                weights /= weights.sum(1, keepdims=True)
                                expected = (weights, scores.sum(0)) if outside else (scores.max(1), weights, scores.sum(1), scores)
                                for actual, ref in zip(program(), expected):
                                    np.testing.assert_allclose(actual, ref, rtol=3e-5, atol=3e-6)
                                arrays['bias'][...] *= .5
                            print('COMPOSITION_REGION_PASS', backend, outside, k, len(plan.stages), flush=True)
                    a, b = input_tensor('a', (7, 13)), input_tensor('b', (13, 0))
                    empty = a @ b
                    kernel = Kernel('empty_column_roots', (empty.sum(1), empty.max(1), empty.min(1)))
                    plan = plan_composition(kernel, compiler=compiler, target=pool.target, backend=backend, workers=2)
                    self.assertEqual(len(plan.stages), 1)
                    program = plan.build(compiler, pool=pool).prepare(a=np.ones((7, 13), 'f4'), b=np.empty((13, 0), 'f4'))
                    for actual, value in zip(program(), (0., -np.inf, np.inf)):
                        np.testing.assert_array_equal(actual, np.full((7,), value, 'f4'))
                    print('EMPTY_COLUMN_REGION_PASS', backend, flush=True)


if __name__ == '__main__': unittest.main()
