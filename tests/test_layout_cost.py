"""Conflicting consumer layouts share actual preparation and storage facts."""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, input_tensor
from aks.composition_layout import _column_export_candidates
from aks.layout_cost import refine_layout, layout_tradeoffs, relayout
from aks.tuning import _composition_plan
from test_auto_schedule import TARGET, offline_compiler
from test_composition import samples
from test_composition_layout import config


def fixture(kind='mixed', shape=(65, 33, 97, 17)):
    m, k, n, r = shape
    x, a = input_tensor('x', (m, k)), input_tensor('a', (k, n))
    y = x @ a
    z = input_tensor('u', (m, k)) @ input_tensor('v', (k, n))
    if kind == 'epilogue':
        y = y + input_tensor('bias', (n,))
        z = z * .5
    b = input_tensor('b', (n, r))
    c, d = input_tensor('c', (r, m)), input_tensor('d', (r+2, m))
    if kind == 'uniform':
        outputs = (y@b, z@b)
    elif kind == 'transpose':
        outputs = (y@b, y.T@c.T, y.T@d.T, z@b)
    else:
        outputs = (y@b, c@y, d@y, z@b)
    if kind == 'public':
        outputs = (*outputs, y)
    graph = Kernel('layout_cost_'+kind, outputs)
    return graph, samples(graph)


def choices(graph, values, compiler, target, pool, backend='c'):
    original = config(backend=backend)
    plan = _composition_plan(original, compiler, graph, target, pool)
    initial = _column_export_candidates(plan, values, compiler=compiler)
    refined = refine_layout(plan, initial, values, compiler=compiler)
    layouts = ((), initial, initial if refined is None else refined['layout'])
    return tuple(replace(original, partition=replace(original.partition, column_major=layout))
                 for layout in layouts), refined


class LayoutCostTests(unittest.TestCase):
    def test_mixed_consumers_reduce_real_active_preparation(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        for backend in ('c', 'llvm'):
            for kind in ('mixed', 'epilogue', 'transpose'):
                graph, values = fixture(kind)
                with patch('numpy.empty', side_effect=AssertionError('planning allocated')), \
                     patch('subprocess.run', side_effect=AssertionError('planning compiled')):
                    configs, row = choices(graph, values, compiler, TARGET, pool, backend)
                self.assertIsNotNone(row, (kind, backend))
                self.assertTrue(set(row['layout']) < set(configs[1].partition.column_major))
                self.assertLess(row['selected']['work']['production_bytes'], row['initial']['work']['production_bytes'])
                self.assertLessEqual(row['selected']['workspace_bytes'], row['initial']['workspace_bytes'])
                self.assertLessEqual(row['probes'], row['max_probes'])
                plan = _composition_plan(configs[0], compiler, graph, TARGET, pool)
                found = _column_export_candidates(plan, values, compiler=compiler, alternatives=True)
                self.assertEqual(found, (configs[1].partition.column_major, row['layout']))
                rebuilt = _composition_plan(configs[2], compiler, graph, TARGET, pool)
                inspected = relayout(plan, row['layout'], compiler)
                self.assertEqual(rebuilt.estimate, inspected.estimate)
                self.assertEqual(rebuilt.column_major, inspected.column_major)
                self.assertEqual(rebuilt.dependencies, inspected.dependencies)
                self.assertEqual(rebuilt.intermediate_layout, inspected.intermediate_layout)
                for actual, expected in zip(inspected.stages, rebuilt.stages):
                    self.assertEqual(actual.kernel.to_dict(), expected.kernel.to_dict())
                    self.assertEqual((actual.inputs, actual.outputs, actual.schedule),
                                     (expected.inputs, expected.outputs, expected.schedule))

    def test_uniform_and_public_outputs_remain_unchanged(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        for kind in ('uniform', 'public'):
            graph, values = fixture(kind)
            configs, row = choices(graph, values, compiler, TARGET, pool)
            self.assertIsNone(row)
            plan = _composition_plan(configs[0], compiler, graph, TARGET, pool)
            for layout in _column_export_candidates(plan, values, compiler=compiler, alternatives=True):
                self.assertFalse(set(layout) & set(plan.output_ids))

    def test_unknown_costs_and_existing_candidate_budget_are_preserved(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        graph, values = fixture()
        plan = _composition_plan(config(), compiler, graph, TARGET, pool)
        layout = _column_export_candidates(plan, values, compiler=compiler)
        self.assertIsNone(refine_layout(plan, layout, None, compiler=compiler))
        self.assertIsNone(refine_layout(plan, layout, values, compiler=None))
        with patch('aks.layout_cost.relayout', side_effect=AssertionError('no distinct nonempty subset')):
            self.assertIsNone(refine_layout(plan, layout[:1], values, compiler=compiler))
        with patch('aks.layout_cost._inspect_composition_preparations', side_effect=NotImplementedError('unknown')):
            self.assertIsNone(refine_layout(plan, layout, values, compiler=compiler))
        with patch('aks.layout_cost.refine_layout', side_effect=AssertionError('budget exceeded')):
            self.assertEqual(layout_tradeoffs(plan, (layout, (layout[0],)), values, compiler=compiler),
                             (layout, (layout[0],)))
            self.assertEqual(layout_tradeoffs(plan, (), values, compiler=compiler), ())
        self.assertIsNone(refine_layout(plan, tuple(range(17)), values, compiler=compiler))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled Arm execution required')
class NativeLayoutCostTests(unittest.TestCase):
    def test_whole_compositions_guards_rebinding_and_exports(self):
        from aks import ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from aks.tuning import _build_candidate
        compiler, backend = Compiler(), os.environ['AKS_LAYOUT_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'layout-cost'
        root.mkdir(parents=True, exist_ok=True)
        records = []
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for shape in ((19, 35, 37, 17), (65, 33, 97, 17)):
                for kind in ('mixed', 'epilogue', 'transpose', 'uniform', 'public'):
                    graph, initial = fixture(kind, shape)
                    configs, cost = choices(graph, initial, compiler, pool.target, pool, backend)
                    old = _build_candidate(configs[0], compiler, graph, pool.target, pool, initial)
                    new = _build_candidate(configs[-1], compiler, graph, pool.target, pool, initial)
                    scratch = guarded_empty((new.workspace_bytes,), 'u1')
                    for layout in ('C', 'F', 'negative'):
                        values = {n:np.array(v, order='F' if layout == 'F' else 'C') for n,v in initial.items()}
                        if layout == 'negative': values = {n:v[::-1] for n,v in values.items()}
                        reference = old.prepare(**values)
                        call = new.prepare(**values, workspace=scratch.array, policy='ready',
                                           buffer_checks='native', dispatch='native')
                        for _ in range(2):
                            values['x'] *= .5
                            scratch.array.fill(173)
                            expected = graph.interpret(**values)
                            for actual, ref, oracle in zip(call(), reference(), expected):
                                np.testing.assert_allclose(actual, ref, rtol=8e-4, atol=3e-4)
                                np.testing.assert_allclose(actual, oracle, rtol=8e-4, atol=3e-4)
                            scratch.check()
                        bindings = dict(values, **{'out'+str(i):a for i,a in enumerate(call.outputs)})
                        path = root/(kind+'-'+str(shape[0])+'-'+layout)
                        export_program(call.graph, path, bindings=bindings)
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                            with ProgramBundle(path).prepare(bindings, pool=pool) as loaded:
                                loaded()
                                for actual, ref in zip(call.outputs, reference()):
                                    np.testing.assert_allclose(actual, ref, rtol=8e-4, atol=3e-4)
                        records.append(dict(kind=kind, shape=shape, layout=layout, cost=cost, status='passed'))
        (root/'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')


if __name__ == '__main__': unittest.main()
