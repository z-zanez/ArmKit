"""Top-k search-space identity, legality, workspace and measured-tuner handoff."""

import unittest
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from aks import Kernel, Target, TuningDatabase, input_tensor, plan_schedules, tune_auto
from aks.auto_schedule import SchedulePlan
from aks.tuning_database import _key
from test_auto_schedule import TARGET, offline_compiler


class SelectionDiscoveryTests(unittest.TestCase):
    def test_default_compatibility_and_focused_candidates(self):
        x = input_tensor('x', (7, 67))
        for graph in (Kernel('select', x.topk(3)), Kernel('plain', x + 1)):
            for backend in ('c', 'llvm'):
                options = dict(compiler=offline_compiler(), target=TARGET, backend=backend, threads=2)
                original = plan_schedules(graph, **options)
                self.assertEqual(original.report, plan_schedules(graph, selection_blocks=[], **options).report)
                self.assertNotIn('selection_blocks', original.report)
        graph = Kernel('select', x.topk(3))
        plan = plan_schedules(graph, selection_blocks=(4, 16), **options)
        self.assertEqual(plan.report['selection_blocks'], [4, 16])
        serial = [c for c in plan.configurations if c.schedule.threads == 1]
        self.assertEqual([c.schedule.selection_block for c in serial], [0, 4, 16])
        self.assertEqual(plan.configurations[:3], tuple(serial))
        self.assertEqual(len(plan.configurations), 12)
        self.assertEqual(len(set(plan.configurations)), 12)
        self.assertEqual(SchedulePlan(plan.report).configurations, plan.configurations)
        self.assertFalse(plan.report['execution_performed'])
        self.assertFalse(plan.report['performance_predicted'])

    def test_scalar_fallback_workspace_limits_and_equivalent_sources(self):
        x = input_tensor('x', (3, 4097))
        graph = Kernel('select', x.topk(3))
        for target in (TARGET, Target('aarch64-linux-gnu')):
            options = dict(compiler=offline_compiler(), target=target, selection_blocks=(4, 16))
            limited = plan_schedules(graph, workspace_limit=2048, **options)
            self.assertTrue(limited.configurations)
            self.assertTrue(all(c.schedule.selection_block for c in limited.configurations))
            self.assertTrue(any(row['status'] == 'workspace-skipped' and
                                not row['configuration']['schedule'].get('selection_block')
                                for row in limited.report['candidates']))
            empty = plan_schedules(Kernel('empty', x.topk(0)), **options)
            self.assertEqual(len(empty.configurations), 1)
            duplicates = [r for r in empty.report['candidates'] if r['status'] == 'source-equivalent']
            self.assertEqual(len(duplicates), 2)
            self.assertTrue(all(r['equivalent_to'] == 0 for r in duplicates))
        f64 = Kernel('double', input_tensor('x', (3, 17), 'f64').topk(3))
        plan = plan_schedules(f64, compiler=offline_compiler(), target=TARGET, selection_blocks=(4,))
        self.assertEqual([c.schedule.matrix_engine for c in plan.configurations], ['scalar', 'scalar'])
        self.assertTrue(any(r['status'] == 'unsupported' for r in plan.report['candidates']))

    def test_validation_before_hardware_filtering_and_nested_topk(self):
        x = input_tensor('x', (7, 67))
        graph = Kernel('select', x.topk(3))
        for target in (TARGET, Target('other')):
            options = dict(compiler=offline_compiler(), target=target)
            for blocks in (None, True, 4, {4, 8}, (True,), (0,), (3,), (4, 4), (2**31,)):
                with self.assertRaisesRegex(ValueError, 'selection_blocks'):
                    plan_schedules(graph, selection_blocks=blocks, **options)
            for bad in (Kernel('plain', x + 1), Kernel('sort', x.sort())):
                with self.assertRaisesRegex(ValueError, 'strict topk'):
                    plan_schedules(bad, selection_blocks=(4,), **options)
            nested = Kernel('nested', x.topk(5)[0].topk(2))
            with self.assertRaisesRegex(ValueError, 'every topk k'):
                plan_schedules(nested, selection_blocks=(4,), **options)
            self.assertTrue(plan_schedules(nested, selection_blocks=(8,), **options).configurations)
            with self.assertRaisesRegex(ValueError, 'matrix-specific'):
                plan_schedules(graph, selection_blocks=(4,), search_space='resource-aware', **options)

    def test_wrapper_symbolic_binding_cache_and_ordered_choice_identity(self):
        graph = Kernel('select', input_tensor('x', ('B', 'N')).topk(3))
        inputs = {'x': np.ones((7, 67), 'f4')}
        with patch('aks.auto_schedule.tune', return_value='selected') as tuner:
            result = tune_auto(graph, inputs, compiler=offline_compiler(), target=TARGET,
                pool=SimpleNamespace(cpus=(0, 1)), selection_blocks=(16, 4), reference=(),
                rtol=0, atol=0, environment={'memory': 'test'})
        self.assertEqual(result, 'selected')
        args, options = tuner.call_args
        self.assertTrue(args[0].is_concrete)
        self.assertNotIn('selection_blocks', options)
        self.assertEqual(options['environment']['aks_schedule_discovery']['selection_blocks'], [16, 4])
        self.assertEqual([c.schedule.selection_block for c in args[2][:3]], [0, 16, 4])
        plans = [plan_schedules(graph.bind(inputs), compiler=offline_compiler(), target=TARGET,
                               selection_blocks=b) for b in ((), (4,), (16,), (4, 16), (16, 4))]
        search = dict(rounds=4, repetitions=2, warmups=1, max_candidates=16, workspace_limit=1024, max_seconds=60)
        keys = [_key({}, p.configurations, 0, 0, search) for p in plans]
        self.assertEqual(len(keys), len(set(keys)))
        with tempfile.TemporaryDirectory() as temporary:
            database = TuningDatabase(Path(temporary) / 'policies.sqlite3')
            with patch('aks.auto_schedule.tune_cached', return_value='cached') as tuner:
                result = tune_auto(graph, inputs, compiler=offline_compiler(), target=TARGET,
                    database=database, selection_blocks=(4,), reference=(), rtol=0, atol=0,
                    environment={'memory': 'test'})
            self.assertEqual(result, 'cached')
            self.assertIs(tuner.call_args.kwargs['database'], database)

    def test_example_reference_and_budget(self):
        from examples.tuned_topk import make_problem
        for shape, count in (((1, 1), 1), ((7, 67), 3), ((3, 129), 17)):
            graph, inputs, reference = make_problem(shape, count)
            for actual, expected in zip(graph.interpret(**inputs), reference):
                np.testing.assert_array_equal(actual, expected)
        for shape, count in (((0, 17), 3), ((1,), 1), ((3, 17), 0), ((3, 17), 18)):
            with self.assertRaises(ValueError): make_problem(shape, count)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm selection job required')
class NativeSelectionDiscoveryTests(unittest.TestCase):
    def test_search_cache_and_fresh_process_aot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'selection-discovery'
            for backend in ('llvm', 'c'):
                subprocess.run([sys.executable, '-m', 'examples.tuned_topk', '--backend', backend,
                                '--directory', str(root / backend)], check=True,
                               cwd=Path(__file__).resolve().parents[1])


if __name__ == '__main__': unittest.main()
