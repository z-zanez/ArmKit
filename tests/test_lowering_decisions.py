"""Selection evidence follows the lowered program without changing identity."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks.arm_pipeline import planned_arm_program
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.compilation_reuse import clone_program
from aks.lowered_work import emission_work, grid_work
from aks.lowering_decisions import report
from test_auto_schedule import offline_compiler
from test_consumer_stream_tails import graph, shared_graph, SCHEDULE
from test_fp32_stream_policy import TARGET


class LoweringDecisionTests(unittest.TestCase):
    def test_actual_consumer_width_and_hardware_rejections(self):
        for columns, reason in ((19, None), (65, 'consumer-width-exceeds-za-budget')):
            program = planned_arm_program(graph(33, 17, columns), 'c', SCHEDULE, TARGET)
            result = report(program)
            matches = [r for r in result['decisions'] if r['path'] == 'mapped_consumer'
                       and r['operation'] == 'matmul']
            self.assertTrue(matches)
            self.assertEqual(matches[-1]['reason'], reason)
            self.assertEqual(matches[-1]['shape'], (17, columns))
            self.assertEqual(matches[-1]['operand_shapes'], ((17, 33), (33, columns)))
            selected = any(s['markers'].get('mapped_consumer') for s in result['emitted_sites'])
            self.assertEqual(selected, reason is None)
            self.assertFalse(result['runtime_execution_proven'])
        target = replace(TARGET, features=tuple(f for f in TARGET.features if f != 'sme-fa64'))
        program = planned_arm_program(graph(33, 17, 19), 'c', SCHEDULE, target)
        self.assertIn('requires-sme-fa64', [r['reason'] for r in report(program)['decisions']])

    def test_emission_identity_and_clones_ignore_diagnostic_payload(self):
        kernel = graph(33, 17, 19)
        for backend, emitter in (('c', ArmCEmitter()), ('llvm', ArmLLVMEmitter())):
            program = planned_arm_program(kernel, backend, SCHEDULE, TARGET)
            with patch('aks.lowering_decisions.record'):
                control = planned_arm_program(kernel, backend, SCHEDULE, TARGET)
            self.assertTrue(program.lowering_decisions)
            self.assertFalse(control.lowering_decisions)
            self.assertEqual(program, replace(program, lowering_decisions=()))
            self.assertEqual(emitter.emit(program), emitter.emit(control))
            compiler = offline_compiler()
            source, _, metadata = compiler._source(kernel, backend, SCHEDULE, TARGET)
            with patch('aks.lowering_decisions.record'):
                other_source, _, other_metadata = compiler._source(kernel, backend, SCHEDULE, TARGET)
            self.assertEqual((source, metadata), (other_source, other_metadata))
            cloned = clone_program(program)
            self.assertEqual(report(cloned), report(program))
            work = emission_work(program, backend)
            self.assertEqual(work['lowering_selection']['decisions'], report(program)['decisions'])
            json.dumps(work)
            work['lowering_selection']['decisions'].clear()
            self.assertTrue(report(program)['decisions'])

    def test_shared_stages_report_selected_exports_and_preserve_sources(self):
        from aks.grid_shared_packing import lower
        from aks.grid_shared_launch import stage_sources
        kernel, schedule, grid, _ = shared_graph(96, 32, 32, 64)
        compiler = offline_compiler()
        plan = lower(kernel, schedule, TARGET, grid, domain_workers=2)
        self.assertIsNotNone(plan)
        decisions = report(plan.computation)['decisions']
        for path in ('mapped_consumer', 'mapped_epilogue'):
            self.assertTrue(any(r['path'] == path and r['status'] == 'selected' for r in decisions))
        with patch('aks.lowering_decisions.record'):
            control = lower(kernel, schedule, TARGET, grid, domain_workers=2)
        for backend in ('c', 'llvm'):
            def artifacts(value):
                return [(stage.role, stage.task, source, metadata)
                        for stage, source, metadata in stage_sources(value, compiler, backend, TARGET)]
            self.assertEqual(artifacts(plan), artifacts(control))
            work = grid_work(compiler, kernel, schedule, None, plan, TARGET, backend, grid, emission=True)
            compute = [r for r in work['stages'] if r['role'] == 'compute']
            self.assertEqual(len(compute), 1)
            self.assertEqual(compute[0]['lowering_selection']['decisions'], decisions)

    def test_preparation_reuse_excludes_only_nonsemantic_fields(self):
        from aks.grid_preparation_reuse import _key
        kernel = graph(33, 17, 19)
        program = planned_arm_program(kernel, 'c', SCHEDULE, TARGET)
        record = SimpleNamespace(value=kernel.outputs[0], axes=(), iteration=False,
                                 trips=1, grid=(1,), bytes=64)
        stripped = replace(program, lowering_decisions=())
        self.assertEqual(_key(record, program, 64), _key(record, stripped, 64))
        self.assertNotEqual(_key(record, program, 64),
                            _key(record, replace(stripped, workspace_bytes=program.workspace_bytes+64), 64))

    def test_normal_candidate_reports_and_tuning_identity(self):
        from copy import deepcopy
        from aks import ExecutionResources, TensorType, jit
        from aks.grid_source_candidates import source_grid_candidates
        from aks.logical_cache_request import identity, POLICY
        from examples.source_block_attention import attention
        arrays = (TensorType((4, 65, 64), 'f32'),) * 4
        options = dict(query_rows=32, key_rows=32, probability_dtype='f32')
        for backend in ('c', 'llvm'):
            with jit(attention, compiler=offline_compiler(), backend=backend,
                     resources=ExecutionResources(TARGET, 2, 768 << 10)) as fn:
                candidates, result = source_grid_candidates(fn[(3, 4)], arrays, options, limit=1)
            self.assertTrue(candidates)
            self.assertTrue(all('lowering_selection' in stage for stage in
                candidates[0].record['plan']['lowered_work']['stages']))
            result = dict(cache_identity=POLICY, candidates=[c.record for c in candidates])
            without = deepcopy(result)
            for row in without['candidates']:
                for stage in row.get('plan', {}).get('lowered_work', {}).get('stages', ()):
                    stage.pop('lowering_selection', None)
            self.assertEqual(identity(result), identity(without))
