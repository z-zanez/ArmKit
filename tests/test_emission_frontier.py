"""One-use emission IR ownership preserves code, costs and scope boundaries."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import deepcopy
from dataclasses import replace
import os
import unittest
from unittest.mock import patch
from aks import Kernel, Schedule, input_tensor
from aks.compilation_reuse import (_ACTIVE, _EmissionReplay, arm_program,
    arm_emitter, arm_emission_program, compilation_scope, clone_program,
    remember_emission_program)
from aks.lowered_work import emission_work, grid_work
from test_auto_schedule import TARGET, offline_compiler
from aks.arm_codegen import ArmLLVMEmitter
production_prepare = ArmLLVMEmitter.prepare_program


def legacy_source(compiler, graph, backend, schedule, target=TARGET):
    program = arm_program(compiler, graph, backend, schedule, target)
    source = arm_emitter(backend, schedule.matrix_engine).emit(program)
    metadata = compiler._source_metadata(program, backend, target, source, kernel=graph)
    return source, metadata['flags'], metadata


class EmissionFrontierTests(unittest.TestCase):
    def setUp(self):
        self.compiler = offline_compiler()
        self.graph = Kernel('frontier', input_tensor('a',(19,37)) @ input_tensor('b',(37,29)))
        self.schedule = Schedule(matrix_engine='sme',tile=(16,16,1))
        def admit(emitter, program):
            result = production_prepare(emitter, program)
            emitter._extracted_vector_phases = True
            return result
        policy = patch.object(ArmLLVMEmitter,'prepare_program',admit)
        policy.start()
        self.addCleanup(policy.stop)

    def source(self, graph=None, backend='llvm', schedule=None, target=TARGET):
        return self.compiler._source(graph or self.graph,backend,schedule or self.schedule,target)

    def consume(self, graph=None, backend='llvm', schedule=None, target=TARGET):
        return arm_emission_program(self.compiler,graph or self.graph,backend,schedule or self.schedule,target)

    def test_sources_metadata_and_work_match_previous_frontier(self):
        pointwise = Kernel('pointwise',input_tensor('x',(9,131)).exp())
        for graph,schedule in ((self.graph,self.schedule),(pointwise,Schedule(matrix_engine='sve',tile=(1,64,1)))):
            for backend in ('c','llvm'):
                expected = legacy_source(self.compiler,graph,backend,schedule)
                original = arm_program(self.compiler,graph,backend,schedule,TARGET)
                costs = emission_work(clone_program(original),backend)
                with compilation_scope(self.compiler,lowering=True,preparation=True):
                    self.assertEqual(self.source(graph,backend,schedule),expected)
                    report = grid_work(self.compiler,graph,schedule,None,None,TARGET,backend,(1,),emission=True)
                    self.assertEqual(report['stages'][0]['operations'],costs['operations'])

    def test_source_and_cost_prepare_once_then_consumed_ir_is_not_replayed(self):
        from aks.arm_codegen import ArmLLVMEmitter
        prepare = ArmLLVMEmitter.prepare_program
        with patch.object(ArmLLVMEmitter,'prepare_program',autospec=True,side_effect=prepare) as calls:
            with compilation_scope(self.compiler,lowering=True,preparation=True):
                source = self.source()
                state = _ACTIVE.get()
                self.assertEqual(len(state.frontiers.values),1)
                first = self.consume()
                self.assertFalse(state.frontiers.values)
                self.assertEqual(calls.call_count,1)
                expected = clone_program(first)
                first.body.clear()
                second = self.consume()
                self.assertEqual(second,expected)
                self.assertEqual(calls.call_count,2)
                self.assertEqual(self.source(),source)
                self.assertFalse(state.frontiers.values)
                self.assertLessEqual(state.frontiers.retained_bytes,32<<20)

    def test_source_metadata_cannot_mutate_pending_cost_plans(self):
        with compilation_scope(self.compiler,lowering=True,preparation=True):
            metadata = self.source()[2]
            expected = deepcopy(metadata['block_plan'])
            metadata['block_plan'].clear()
            consumed = self.consume()
            self.assertEqual(consumed.block_plan,expected)
            self.assertTrue(expected)

    def test_capacity_and_oversize_fall_back_without_wrong_reuse(self):
        other = Kernel('other',input_tensor('a',(17,37)) @ input_tensor('b',(37,29)))
        for budget in (1,32<<20):
            with compilation_scope(self.compiler,lowering=True,preparation=True):
                state = _ACTIVE.get()
                state.frontiers = _EmissionReplay(self.compiler,max_entries=1,max_bytes=budget)
                self.source(); self.source(other)
                self.assertLessEqual(len(state.frontiers.values),1)
                a,b = self.consume(),self.consume(other)
                self.assertEqual(a.kernel,self.graph)
                self.assertEqual(b.kernel,other)
                self.assertFalse(state.frontiers.values)
                self.assertLessEqual(state.frontiers.retained_bytes,budget)

    def test_mismatched_keys_cannot_consume_pending_program(self):
        with compilation_scope(self.compiler,lowering=True,preparation=True):
            self.source()
            state = _ACTIVE.get()
            other = Kernel('changed',input_tensor('a',(17,37)) @ input_tensor('b',(37,29)))
            self.consume(other)
            self.consume(backend='c')
            self.consume(schedule=replace(self.schedule,tile=(16,32,1)))
            self.consume(target=replace(TARGET,sme_bits=256,sve_bits=256))
            self.compiler.identity = dict(self.compiler.identity,extra='different')
            self.consume()
            self.assertEqual(len(state.frontiers.values),1)
            self.compiler.identity.pop('extra')
            self.consume()
            self.assertFalse(state.frontiers.values)

    def test_exception_thread_process_and_closed_scope_boundaries(self):
        with self.assertRaisesRegex(RuntimeError,'end scope'):
            with compilation_scope(self.compiler,lowering=True,preparation=True):
                self.source()
                state = _ACTIVE.get()
                ctx = copy_context()
                with ThreadPoolExecutor(max_workers=1) as workers:
                    workers.submit(ctx.run,self.consume).result()
                with patch('aks.compilation_reuse.os.getpid',return_value=os.getpid()+1):
                    self.consume()
                self.assertEqual(len(state.frontiers.values),1)
                closed = copy_context()
                raise RuntimeError('end scope')
        self.assertFalse(state.frontiers.active)
        self.assertFalse(state.frontiers.values)
        self.assertTrue(closed.run(self.consume).body)

    def test_ordinary_lowering_and_c_costs_do_not_retain_prepared_ir(self):
        self.source()
        for preparation,backend in ((False,'llvm'),(True,'c')):
            with compilation_scope(self.compiler,lowering=True,preparation=preparation):
                self.source(backend=backend)
                self.consume(backend=backend)
                self.assertIsNone(_ACTIVE.get().frontiers)

    def test_admission_requires_extracted_vector_phases(self):
        from test_vector_phases import fixture
        emitter = ArmLLVMEmitter()
        production_prepare(emitter, fixture())
        self.assertTrue(emitter._extracted_vector_phases)
        ordinary = arm_program(self.compiler,self.graph,'llvm',self.schedule,TARGET)
        production_prepare(emitter, ordinary)
        self.assertFalse(emitter._extracted_vector_phases)

    def test_failed_emission_does_not_publish_incomplete_program(self):
        from aks.arm_codegen import ArmLLVMEmitter
        with compilation_scope(self.compiler,lowering=True,preparation=True):
            with patch.object(ArmLLVMEmitter,'emit_prepared',side_effect=ValueError('invalid emission')):
                with self.assertRaisesRegex(ValueError,'invalid emission'):
                    self.source()
            self.assertIsNone(_ACTIVE.get().frontiers)
            self.assertTrue(self.consume().body)
