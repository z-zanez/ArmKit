"""Joint discovery uses actual lowering; portable execution is reference-only."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (GroupScheduleConfig, Kernel, KernelGroup, Schedule, input_tensor,
                 plan_group_schedules)
from aks.auto_schedule import SchedulePlan
from test_auto_schedule import TARGET, offline_compiler
import test_group
from test_group import matrix


def fixture():
    group = KernelGroup('unequal', (matrix('large', 65, 33, 9), matrix('small', 3, 7, 5, 'i8')))
    arrays = (dict(a=np.arange(65*9, dtype='f4').reshape(65, 9)/100, b=np.ones((9, 33), 'f4')),
              dict(a=np.arange(15, dtype='i1').reshape(3, 5)[:, ::-1], b=np.ones((5, 7), 'i1')))
    return group, arrays


class GroupDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.compiler = offline_compiler()
        self.group, self.arrays = fixture()

    def plan(self, **kwargs):
        return plan_group_schedules(self.group, compiler=self.compiler, target=TARGET, workers=2, **kwargs)

    def test_joint_estimates_match_compiler_and_have_one_pool_budget(self):
        for backend in ('llvm', 'c'):
            with patch('subprocess.run', side_effect=AssertionError('discovery compiled')):
                plan = self.plan(backend=backend, max_candidates=14)
            report = plan.report
            self.assertEqual(len(report['candidates']), 14)
            self.assertTrue(report['truncated'])
            self.assertEqual(len(set(plan.configurations)), len(plan.configurations))
            self.assertFalse(report['compilation_performed'])
            self.assertFalse(report['performance_predicted'])
            self.assertFalse(report['binding_dependencies_checked'])
            for row, config in zip(report['candidates'], plan.configurations):
                actual = self.compiler.inspect_group(self.group, schedules=config.schedules,
                    backend=backend, target=TARGET, workers=2)
                self.assertEqual(row['estimate'], actual.to_dict())
                self.assertEqual(row['estimate']['workers'], 2)
                for i, index in enumerate(row['member_rows']):
                    source = report['member_plans'][i]['candidates'][index]
                    self.assertEqual(source['configuration']['schedule'], config.schedules[i].to_dict())
                    self.assertEqual(source['estimate'], row['estimate']['members'][i])
            self.assertEqual({c.policy for c in plan.configurations}, {'static', 'ready'})
            self.assertTrue(any(len({s.threads for s in c.schedules}) == 2 for c in plan.configurations))

    def test_resource_budget_is_aggregate_including_alignment(self):
        schedule = Schedule(matrix_engine='sme')
        def restricted(kernel, **kwargs):
            estimate = self.compiler.inspect(kernel, schedule=schedule, target=TARGET).to_dict()
            return SchedulePlan(dict(candidates=[dict(configuration=dict(schedule=schedule.to_dict(),
                backend='llvm'), estimate=estimate, status='eligible')]))
        sizes = [self.compiler.inspect(k, schedule=schedule, target=TARGET).workspace_bytes
                 for k in self.group.kernels]
        budget = max(sizes)
        self.assertGreater(sum((n+63)//64*64 for n in sizes), budget)
        with patch('aks.group_schedule.plan_schedules', side_effect=restricted):
            plan = self.plan(workspace_limit=budget)
        self.assertFalse(plan.configurations)
        self.assertTrue(all(r['status'] == 'workspace-skipped' for r in plan.report['candidates']))
        self.assertFalse(plan.report['truncated'])
        with patch('aks.group_schedule.plan_schedules', side_effect=restricted):
            exact = self.plan(workspace_limit=sum((n+63)//64*64 for n in sizes))
        self.assertEqual(len(exact.configurations), 2)

    def test_bounds_determinism_and_defensive_reports(self):
        small, larger = self.plan(max_candidates=3), self.plan(max_candidates=5)
        self.assertEqual(small.report['candidates'], larger.report['candidates'][:3])
        self.assertTrue(small.report['truncated'])
        changed = small.report
        changed['candidates'][0]['configuration']['policy'] = 'invalid'
        self.assertNotEqual(changed, small.report)
        self.assertEqual(small.report, self.plan(max_candidates=3).report)
        config = small.configurations[0]
        self.assertEqual(config, GroupScheduleConfig(config.schedules, config.backend, config.policy))
        self.assertEqual(config.to_dict(), small.report['candidates'][0]['configuration'])

    def test_member_specific_precision_and_bounded_shape_geometry(self):
        group = KernelGroup('mixed', (matrix('float', 65, 33, 9), matrix('bfloat', 17, 19, 7, 'bf16')))
        opts = ({'search_space': 'resource-aware'}, {'bf16_mode': 'sme-standard', 'za_export_rows': (1, 2)})
        plan = plan_group_schedules(group, compiler=self.compiler, target=TARGET, workers=4,
                                    member_options=opts, max_candidates=12)
        for config in plan.configurations:
            self.assertEqual([s.bf16_mode for s in config.schedules], ['strict', 'sme-standard'])
            self.assertTrue(all(s.threads in (1, 4) for s in config.schedules))
        self.assertTrue(plan.configurations)
        self.assertTrue(any(row['configuration']['schedule'].get('shared_packing', False)
                            for row in plan.report['member_plans'][0]['candidates']))
        symbolic = KernelGroup('symbolic', (matrix('one', 'M', 'N', 'K'),)*2)
        arrays = tuple({name: value.astype('f4') for name, value in member.items()} for member in self.arrays)
        bound = symbolic.bind(arrays)
        resolved = plan_group_schedules(bound, compiler=self.compiler, target=TARGET, max_candidates=1)
        self.assertEqual([p['kernel']['outputs'] for p in resolved.report['member_plans']],
                         [k.to_dict(include_sources=False)['outputs'] for k in bound.kernels])

    def test_unavailable_members_empty_groups_and_duplicate_discovery(self):
        with patch('aks.group_schedule.plan_schedules', return_value=SchedulePlan(dict(candidates=[]))):
            missing = self.plan()
        self.assertEqual(missing.report['members_without_candidates'], [0, 1])
        self.assertFalse(missing.configurations)
        empty = plan_group_schedules(KernelGroup('empty', ()), compiler=self.compiler, target=TARGET,
                                     policies=('caller',), max_candidates=1)
        self.assertEqual(empty.configurations, (GroupScheduleConfig((), policy='caller'),))
        self.assertEqual(empty.report['candidates'][0]['estimate']['workspace_bytes'], 0)
        self.assertFalse(empty.report['truncated'])
        from aks.auto_schedule import plan_schedules
        with patch('aks.group_schedule.plan_schedules', wraps=plan_schedules) as discover:
            repeated = plan_group_schedules(KernelGroup('repeat', (self.group.kernels[0],)*3),
                                             compiler=self.compiler, target=TARGET)
        self.assertEqual(discover.call_count, 1)
        row = repeated.report['candidates'][0]['estimate']
        self.assertEqual(row['task_count'], sum(m['task_count'] for m in row['members']))
        self.assertEqual(row['workspace_bytes'], sum((m['workspace_bytes']+63)//64*64 for m in row['members']))

    def test_invalid_requests_do_not_hide_internal_errors(self):
        for options in (dict(max_candidates=True), dict(max_candidates=0), dict(workspace_limit=-1),
                        dict(policies='static'), dict(policies=()), dict(policies=('ready', 'ready')),
                        dict(member_options=({},)), dict(member_options={'threads': 1}),
                        dict(member_options={'backend': 'c'}), dict(backend='cuda')):
            with self.assertRaises((ValueError, TypeError)): self.plan(**options)
        for workers in (True, 0):
            with self.assertRaises(ValueError):
                plan_group_schedules(self.group, compiler=self.compiler, target=TARGET, workers=workers)
        with self.assertRaises(ValueError):
            plan_group_schedules(KernelGroup('unbound', (matrix('x', 'M', 'N', 'K'),)),
                                 compiler=self.compiler, target=TARGET)
        for config in ((object(),), (Schedule(threads=2), Schedule(threads=4))):
            with self.assertRaises((ValueError, TypeError)): GroupScheduleConfig(config)
        with patch.object(self.compiler, 'inspect', side_effect=RuntimeError('lowering defect')):
            with self.assertRaisesRegex(RuntimeError, 'lowering defect'): self.plan()

    def test_nonmatrix_and_empty_members_remain_ordinary_expressions(self):
        x = input_tensor('x', (3, 19))
        group = KernelGroup('expressions', (Kernel('norm', x / (x*x).sum(1, keepdims=True).sqrt()),
                                            matrix('empty', 0, 3, 5), matrix('zero_k', 3, 7, 0)))
        for backend in ('llvm', 'c'):
            plan = plan_group_schedules(group, compiler=self.compiler, target=TARGET,
                                         backend=backend, workers=2, max_candidates=8)
            self.assertTrue(plan.configurations)
            for config, row in zip(plan.configurations, plan.report['candidates']):
                estimate = self.compiler.inspect_group(group, schedules=config.schedules, backend=backend,
                                                       workers=2, target=TARGET)
                self.assertEqual(estimate.to_dict(), row['estimate'])

    def test_candidate_bound_also_applies_to_many_distinct_members(self):
        members = tuple(matrix(f'k{i}', 2+i, 3, 4) for i in range(16))
        group = KernelGroup('many', members)
        plan = plan_group_schedules(group, compiler=self.compiler, target=TARGET,
                                     workers=4, max_candidates=5)
        self.assertEqual(len(plan.report['candidates']), 5)
        self.assertTrue(plan.report['truncated'])
        self.assertEqual(len(plan.report['member_plans']), 16)
        for config in plan.configurations: self.assertEqual(len(config.schedules), 16)

    def test_member_policies_only_collapse_when_graph_overrides_them(self):
        from dataclasses import replace
        from aks.group_schedule import _execution_key
        base = Schedule(matrix_engine='sme', threads=2)
        def restricted(kernel, **kwargs):
            rows = []
            for policy in ('caller', 'static', 'dynamic'):
                schedule = replace(base, task_policy=policy)
                rows.append(dict(configuration=dict(schedule=schedule.to_dict(), backend='llvm'),
                    estimate=self.compiler.inspect(kernel, schedule=schedule, target=TARGET).to_dict(),
                    status='eligible'))
            return SchedulePlan(dict(candidates=rows))
        with patch('aks.group_schedule.plan_schedules', side_effect=restricted):
            plan = self.plan(policies=('static', 'dynamic', 'ready'), max_candidates=32)
        self.assertEqual(len(plan.configurations), 3)
        self.assertGreater(plan.report['policy_equivalent_proposals'], 0)
        self.assertFalse(plan.report['truncated'])
        for policy in ('static', 'dynamic', 'ready'):
            self.assertEqual(_execution_key(GroupScheduleConfig((base,), policy=policy)),
                             _execution_key(GroupScheduleConfig((replace(base, task_policy='caller'),), policy=policy)))
        with patch('aks.group_schedule.plan_schedules', side_effect=restricted):
            plan = self.plan(policies=('auto', 'caller'), max_candidates=32)
        self.assertGreater(len(plan.configurations), 2)
        self.assertEqual(plan.report['policy_equivalent_proposals'], 0)
        for policy in ('auto', 'caller'):
            self.assertNotEqual(_execution_key(GroupScheduleConfig((base,), policy=policy)),
                                _execution_key(GroupScheduleConfig((replace(base, task_policy='caller'),), policy=policy)))

    def test_discovered_groups_execute_through_existing_descriptors(self):
        execution = test_group.GroupTests()
        execution.setUp()
        self.addCleanup(execution.doCleanups)
        from test_ready_graph import ReadyGraphTests
        ready = ReadyGraphTests()
        self.addCleanup(ready.doCleanups)
        _, ready_pool, _, _, _ = ready.fixture()
        for name in ('aks_graph_create', 'aks_pool_run_graph', 'aks_graph_destroy'):
            setattr(execution.pool._handle, name, getattr(ready_pool._handle, name))
        plan = plan_group_schedules(self.group, compiler=execution.compiler, target=TARGET,
                                    workers=2, max_candidates=12)
        for config in plan.configurations:
            executable = execution.compiler.build_group(self.group, pool=execution.pool,
                backend=config.backend, schedules=config.schedules)
            program = executable.prepare(self.arrays, policy=config.policy)
            start = len(execution.fixture.dispatches)
            with patch.object(execution.pool._handle, 'aks_pool_run_graph',
                              wraps=execution.pool._handle.aks_pool_run_graph) as dispatch:
                for outputs, inputs in zip(program(), self.arrays):
                    np.testing.assert_allclose(outputs[0], inputs['a'].astype('f4') @ inputs['b'].astype('f4'),
                                               rtol=1e-6, atol=1e-6)
            self.assertEqual(len(execution.fixture.dispatches)-start+dispatch.call_count, 1)
        self.assertFalse(execution.errors)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME environment')
class NativeGroupDiscoveryTests(unittest.TestCase):
    def test_joint_configurations_native_and_aot(self):
        from aks import CpuTopology, ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        group, arrays = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'group-discovery'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root/'kernels')
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    plan = plan_group_schedules(group, compiler=compiler, target=pool.target,
                                                workers=2, backend=backend, max_candidates=12)
                    (root/f'{backend}-plan.json').write_text(json.dumps(plan.report, indent=2)+'\n')
                    for i, config in enumerate(plan.configurations):
                        executable = compiler.build_group(group, pool=pool, backend=backend,
                                                          schedules=config.schedules)
                        program = executable.prepare(arrays, policy=config.policy,
                                                      buffer_checks='native', dispatch='native')
                        for outputs, inputs in zip(program(), arrays):
                            np.testing.assert_allclose(outputs[0], inputs['a'].astype('f4') @ inputs['b'].astype('f4'),
                                                       rtol=3e-4, atol=3e-4)
                        bindings = {f'g{j}_{name}': value for j, values in enumerate(arrays)
                                    for name, value in values.items()}
                        bindings.update({f'g{j}_out': outputs[0] for j, outputs in enumerate(program.outputs)})
                        directory = export_program(program, root/f'{backend}-{i}', bindings=bindings)
                        with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT compilation')):
                            with ProgramBundle(directory).prepare(bindings, pool=pool,
                                    buffer_checks='native', dispatch='native') as loaded:
                                loaded()
                                for outputs, inputs in zip(program.outputs, arrays):
                                    np.testing.assert_allclose(outputs[0], inputs['a'].astype('f4') @ inputs['b'].astype('f4'),
                                                               rtol=3e-4, atol=3e-4)


if __name__ == '__main__': unittest.main()
