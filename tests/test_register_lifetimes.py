from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from aks.emission_pressure import program_pressure
from aks.lowering import Instruction, Value
from aks.register_lifetimes import LifetimeSamples
from aks.register_pressure import structured_register_liveness


class LifetimeTests(unittest.TestCase):
    def test_long_lived_capture_and_dead_value(self):
        capture, temporary, dead = (Value(name, 'vf32') for name in ('capture', 'temporary', 'dead'))
        predicate = Value('mask', 'vpred16')
        block = [Instruction('load', temporary), Instruction('load', dead),
                 Instruction('use', args=(predicate, capture, temporary))]
        before = deepcopy(block)
        plain = structured_register_liveness(block)
        report = structured_register_liveness(block, explain=True)
        details = report.pop('lifetimes')
        self.assertEqual(report, plain)
        self.assertEqual(block, before)
        values = {row['name']: row for row in details['longest_lived']['simd']}
        self.assertEqual(values['capture']['live_boundaries'], 3)
        self.assertIsNone(values['capture']['definition'])
        self.assertEqual(values['temporary']['definition'], [0])
        self.assertNotIn('dead', values)
        self.assertEqual(details['hotspots']['predicate'][0]['values'][0]['name'], 'mask')
        self.assertFalse(details['execution_weighted'])
        json.dumps(details)

    def test_backedge_solver_does_not_count_repeated_visits(self):
        capture = Value('capture', 'vf32')
        block = [Instruction('for', attrs={'extent': 1000000},
                             body=[Instruction('use', args=(capture,)), Instruction('empty')])]
        details = structured_register_liveness(block, explain=True)['lifetimes']
        self.assertEqual(details['sampled_boundaries'], 3)
        self.assertEqual(details['longest_lived']['simd'][0]['live_boundaries'], 3)
        self.assertEqual(details['longest_lived']['simd'][0]['last_boundary'], [0, 1])

    def test_branch_temporaries_are_separate(self):
        left, right, result = (Value(name, 'vf32') for name in ('left', 'right', 'result'))
        branch = Instruction('if_values', args=(Value('flag', 'bool'), left, right),
            attrs={'results': (result,), 'then_count': 2},
            body=[Instruction('load', left), Instruction('use', args=(left,)),
                  Instruction('load', right), Instruction('use', args=(right,))])
        report = structured_register_liveness([branch, Instruction('use', args=(result,))], explain=True)
        self.assertEqual(report['simd_values'], 1)
        self.assertTrue(all(row['count'] == 1 for row in report['lifetimes']['hotspots']['simd']))

    def test_sample_budget_does_not_report_partial_counts_as_complete(self):
        instruction = Instruction('use')
        samples = LifetimeSamples([instruction], limit=1)
        samples.record(instruction, {Value('first', 'vf32'), Value('second', 'vf32')})
        report = samples.report()
        self.assertEqual(report['status'], 'unknown')
        self.assertNotIn('longest_lived', report)

    def test_helper_register_domains_remain_separate(self):
        outer, inner = Value('outer', 'vf32'), Value('inner', 'vf32')
        program = SimpleNamespace(setup=[], body=[Instruction('load', outer),
            Instruction('arm_stream', body=[Instruction('load', inner), Instruction('use', args=(inner,))]),
            Instruction('use', args=(outer,))])
        report = program_pressure(program, explain=True)
        entry, helper = report['functions']
        self.assertEqual({row['name'] for row in entry['lifetimes']['longest_lived']['simd']}, {'outer'})
        self.assertEqual({row['name'] for row in helper['lifetimes']['longest_lived']['simd']}, {'inner'})
        json.dumps(report)

    def test_default_does_not_collect_lifetimes(self):
        from unittest.mock import patch
        program = SimpleNamespace(setup=[], body=[Instruction('use', args=(Value('value', 'vf32'),))])
        with patch('aks.register_lifetimes.LifetimeSamples', side_effect=AssertionError('unexpected explanation')):
            report = program_pressure(program)
        self.assertNotIn('lifetimes', report['functions'][0])

    def test_compiler_plan_adds_details_without_changing_selected_code(self):
        import tempfile
        from aks import Kernel, Schedule, input_tensor
        from aks.runtime import Compiler
        graph = Kernel('lifetime_plan', input_tensor('values', (64,)) * 2 + 1)
        with tempfile.TemporaryDirectory() as directory:
            compiler = Compiler(cache_dir=directory)
            for workers in (1, 2):
                schedule = Schedule(threads=workers)
                plain = compiler.plan(graph, schedule=schedule, backend='c')
                explained = compiler.plan(graph, schedule=schedule, backend='c', register_lifetimes=True)
                if workers == 1:
                    self.assertIn('register_pressure', explained)
                    del explained['register_pressure']
                else:
                    for child in explained['children'].values():
                        self.assertIn('register_pressure', child)
                        del child['register_pressure']
                self.assertEqual(plain, explained)

    def test_reports_are_stable_across_calls_and_ignore_loop_trip_count(self):
        capture = Value('capture', 'vf32')
        loop = Instruction('for', attrs={'extent': 2}, body=[Instruction('use', args=(capture,))])
        first = structured_register_liveness([loop], explain=True)
        loop.attrs['extent'] = 10000
        self.assertEqual(first, structured_register_liveness([loop], explain=True))

    def test_arm_shared_and_composition_plans_preserve_sources(self):
        from aks import Kernel, Schedule, input_tensor
        from test_auto_schedule import TARGET, offline_compiler
        from test_region_sme import block_graph

        def without_pressure(value):
            if isinstance(value, dict):
                return {key: without_pressure(child) for key, child in value.items()
                        if key != 'register_pressure'}
            if isinstance(value, list):
                return [without_pressure(child) for child in value]
            return value

        left = input_tensor('left', (17, 32))
        middle = input_tensor('middle', (32, 48))
        right = input_tensor('right', (48, 19))
        composite = Kernel('lifetime_composition', (left @ middle).relu() @ right)
        shared = Kernel('lifetime_shared', (left + 1) @ middle)
        cases = ((block_graph(), None), (composite, None),
                 (shared, Schedule(matrix_engine='sme', tile=(16, 64, 32),
                                   threads=2, task_rows=16, shared_packing=True)))
        for backend in ('c', 'llvm'):
            for graph, schedule in cases:
                compiler = offline_compiler()
                options = dict(target=TARGET, backend=backend, schedule=schedule)
                plain = compiler.plan(graph, **options)
                explained = compiler.plan(graph, **options, register_lifetimes=True)
                self.assertEqual(plain, without_pressure(explained))
                self.assertIn('lifetimes', json.dumps(explained))
