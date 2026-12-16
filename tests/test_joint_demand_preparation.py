"""Joint affine representation, producer placement and preparation choices."""
from dataclasses import replace
from itertools import count
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, plan_schedules
from aks.composition import ExpressionPartition
from aks.shared_demand_selection import shared_demand_alternatives
from aks.tuning import TuningConfig, _composition_plan, _inspect_candidate, _build_candidate
from test_auto_schedule import TARGET, offline_compiler
from test_layout_transforms import arrays_for


def fixture(dtype, shape=(17, 65, 33), public=False):
    m, k, n = shape
    x = input_tensor('x', (2*m+1, 2*k+1))
    value = (x+.25)*(x+.125)
    if dtype != 'f32':
        value = value.cast(dtype, **({'rounding':'nearest_even', 'saturate':True} if dtype == 'i8' else {}))
    left, right = value[:m, 1::2], value[m+1:, 1::2]
    b, c = input_tensor('b', (k, n), dtype), input_tensor('c', (k, n), dtype)
    outputs = (left@b, left@c, right@b, right@c)
    return Kernel('affine_fanout', (*outputs, value) if public else outputs)


def base_config(dtype, backend, width=2):
    return TuningConfig(Schedule(matrix_engine='sme', tile=(16, 16*width, 32),
        output_layout='strided', bf16_mode='sme-standard' if dtype == 'bf16' else 'strict'), backend,
        ExpressionPartition(Schedule(matrix_engine='sve', tile=(1, 32, 1),
            output_layout='strided', workspace_reuse=True), _shared_demand=True))


def discover(graph, inputs, compiler, pool, target, backend='c', limit=1 << 30):
    dtype = next(node for node in graph.nodes if node.op == 'matmul').args[0].dtype.value
    original = plan_schedules(graph, compiler=compiler, target=target, backend=backend,
        threads=len(pool.cpus), output_layout='strided', workspace_limit=limit,
        bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
    return shared_demand_alternatives(original, graph, compiler, target, pool, inputs, None)


def joint_rows(report):
    return [r for r in report['candidates'] if 'materialized_intermediates' in r]


class JointDemandPreparationTests(unittest.TestCase):
    def test_complete_choices_remove_intermediates_across_types(self):
        for backend in ('c', 'llvm'):
            for dtype in ('f32', 'f16', 'bf16', 'i8'):
                graph = fixture(dtype)
                inputs = arrays_for(graph, np.random.default_rng(300), 'C')
                compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
                with patch('subprocess.run', side_effect=AssertionError('discovery compiled')):
                    plan = discover(graph, inputs, compiler, pool, TARGET, backend)
                rows = joint_rows(plan.report)
                self.assertEqual(len(rows), 2)
                for row in rows:
                    choice = TuningConfig.from_dict(row['configuration'])
                    self.assertTrue(choice.partition._shared_demand)
                    self.assertTrue(choice.partition._pack_fanout)
                    self.assertTrue(choice.partition.reuse_preparations)
                    ordinary = replace(choice, partition=replace(choice.partition,
                        _pack_fanout=False, reuse_preparations=False, _reuse_scratch=False))
                    base = _composition_plan(ordinary, compiler, graph, TARGET, pool)
                    combined = _composition_plan(choice, compiler, graph, TARGET, pool)
                    self.assertEqual(len(base.intermediate_ids), 2)
                    self.assertEqual(combined.intermediate_ids, ())
                    self.assertEqual(row['estimate'], _inspect_candidate(choice, compiler,
                        graph, TARGET, pool, inputs).to_dict())
                    self.assertLess(row['estimate']['workspace_bytes'], base.workspace_bytes)
                    self.assertGreaterEqual(row['saved_preparation_executions'], 2)
                    self.assertEqual(TuningConfig.from_dict(choice.to_dict()), choice)

    def test_complete_budget_not_parent_budget_and_original_preservation(self):
        graph = fixture('f32')
        inputs = arrays_for(graph, np.random.default_rng(301), 'C')
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        plan = discover(graph, inputs, compiler, pool, TARGET)
        limit = min(row['estimate']['workspace_bytes'] for row in joint_rows(plan.report))
        limited = discover(graph, inputs, compiler, pool, TARGET, limit=limit)
        self.assertTrue(any(row['status']=='eligible' for row in joint_rows(limited.report)))
        parents = [row for row in limited.report['candidates'] if row['configuration'].get('partition', {}).get('version') == 8
                   and 'materialized_intermediates' not in row]
        self.assertTrue(all(row['status']=='workspace-skipped' for row in parents))
        smaller = discover(graph, inputs, compiler, pool, TARGET, limit=limit-1)
        self.assertTrue(all(row['status']=='workspace-skipped' for row in joint_rows(smaller.report)))
        original = plan_schedules(graph, compiler=compiler, target=TARGET, backend='c', threads=2,
            output_layout='strided')
        actual = [row for row in plan.report['candidates']
                  if row['configuration'].get('partition', {}).get('version') != 8]
        self.assertEqual(actual, original.report['candidates'])
        self.assertEqual(plan.configurations[0], original.configurations[0])

    def test_public_producer_and_missing_bindings_remain_safe(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        graph = fixture('f32', public=True)
        inputs = arrays_for(graph, np.random.default_rng(302), 'C')
        self.assertEqual(joint_rows(discover(graph, inputs, compiler, pool, TARGET).report), [])
        graph = fixture('f32')
        plan = discover(graph, None, compiler, pool, TARGET)
        for row in joint_rows(plan.report):
            choice = TuningConfig.from_dict(row['configuration'])
            self.assertFalse(choice.partition.reuse_preparations)
            self.assertFalse(choice.partition._pack_fanout)

    def test_ordinary_automatic_discovery_exposes_joint_choices(self):
        from aks.auto_schedule import _composition_alternatives
        graph = fixture('f32')
        inputs = arrays_for(graph, np.random.default_rng(303), 'C')
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        original = plan_schedules(graph, compiler=compiler, target=TARGET, backend='c', threads=2,
            output_layout='strided')
        result = _composition_alternatives(original, graph, compiler, TARGET, pool, inputs)
        self.assertEqual(len(joint_rows(result.report)), 2)
        self.assertEqual(result.configurations[0], original.configurations[0])


def shared_products(x, b, c):
    value = (x+.25)*(x+.125)
    left, right = value[:17, 1::2], value[18:, 1::2]
    return left@b, left@c, right@b, right@c


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled Arm execution required')
class NativeJointDemandPreparationTests(unittest.TestCase):
    def setUp(self):
        from aks.runtime import Compiler
        from aks.pool import NativePool
        self.root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'joint-demand-preparation'
        self.root.mkdir(parents=True, exist_ok=True)
        self.compiler = Compiler()
        self.pool = NativePool(2, compiler=self.compiler, placement='single-numa')
        self.addCleanup(self.pool.close)
        self.backend = os.environ['AKS_LAYOUT_BACKEND']

    def test_guarded_replay_rebind_and_exports(self):
        from aks import export_program, ProgramBundle
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        records = []
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            graph = fixture(dtype)
            inputs = arrays_for(graph, np.random.default_rng(310), 'C')
            rows = joint_rows(discover(graph, inputs, self.compiler, self.pool,
                self.pool.target, self.backend).report)
            self.assertEqual(len(rows), 2)
            for row in rows:
                choice = TuningConfig.from_dict(row['configuration'])
                width = choice.schedule.tile[1]
                print('JOINT_DEMAND_CASE', dtype, width, flush=True)
                old_choice = base_config(dtype, self.backend, width//16)
                original = _build_candidate(old_choice, self.compiler, graph, self.pool.target, self.pool, inputs)
                exe = _build_candidate(choice, self.compiler, graph, self.pool.target, self.pool, inputs)
                guards = [guarded_empty(n.shape, n.dtype.numpy_name) for n in graph.outputs]
                scratch = guarded_empty((exe.workspace_bytes,), 'u1')
                outputs = tuple(g.array[::-1] for g in guards)
                for layout in ('C', 'F', 'negative', 'alias'):
                    values = arrays_for(graph, np.random.default_rng(311), 'C' if layout=='alias' else layout)
                    if layout == 'alias': values['c'] = values['b']
                    old = original.prepare(**values)
                    call = exe.prepare(**values, outputs=outputs, workspace=scratch.array,
                        buffer_checks='native', dispatch='native')
                    if layout == 'C': self.assertTrue(hasattr(call.graph, 'preparation_plan'))
                    for _ in range(2):
                        values['x'] *= .5
                        for a, b in zip(old(), call()): np.testing.assert_array_equal(a, b)
                        for guard in (*guards, scratch): guard.check()
                    records.append(dict(dtype=dtype, width=width, layout=layout, status='passed',
                        prepared=hasattr(call.graph, 'preparation_plan')))
                    if layout in ('C', 'alias'):
                        bindings = dict(values, **{'out'+str(i):v for i,v in enumerate(outputs)})
                        path = self.root/(dtype+'-'+str(width)+'-'+layout)
                        export_program(call.graph, path, bindings=bindings)
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('deployment compiled')):
                            with ProgramBundle(path).prepare(bindings, pool=self.pool) as deployed:
                                deployed()
                                actual = tuple(v.copy() for v in outputs)
                                for a, b in zip(actual, call()): np.testing.assert_array_equal(a, b)
        (self.root/'replay.json').write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')

    @patch('aks.tuning.time.perf_counter_ns', side_effect=count(1, 1000))
    def test_source_choice_cache_and_compiler_free_export(self, clock):
        from aks import jit, load_function, TuningDatabase
        from aks.runtime import Compiler
        graph = fixture('f32')
        inputs = arrays_for(graph, np.random.default_rng(312), 'C')
        with jit(shared_products, compiler=self.compiler, pool=self.pool, backend=self.backend) as function:
            options = dict(rtol=5e-4, atol=4e-4,
                environment={'scope':'synthetic-clock-integration-not-performance'},
                tuning={'rounds':2, 'repetitions':1, 'warmups':0})
            choice = TuningConfig.from_dict(joint_rows(discover(graph, inputs, self.compiler,
                self.pool, self.pool.target, self.backend).report)[0]['configuration'])
            database = TuningDatabase(self.root/'source.sqlite')
            args = tuple(inputs[n] for n in ('x', 'b', 'c'))
            result = function.tune(*args, configurations=(choice,), reference=graph.interpret(**inputs),
                database=database, **options)
            with patch('aks.tuning.paired_rounds', side_effect=AssertionError('cache retimed')):
                cached = function.tune(*args, configurations=(choice,), reference=graph.interpret(**inputs),
                    database=database, **options)
            self.assertTrue(cached.reused)
            expected = tuple(v.copy() for v in result.call())
            path = result.call.export(self.root/'function')
        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('export compiled')):
            with load_function(path, pool=self.pool) as loaded:
                for a,b in zip(loaded(*args), expected): np.testing.assert_array_equal(a,b)
        (self.root/'source.json').write_text(json.dumps(dict(status='passed', cached=True, exported=True,
            scope='synthetic-clock integration; not timing evidence'))+'\n')


if __name__ == '__main__': unittest.main()
