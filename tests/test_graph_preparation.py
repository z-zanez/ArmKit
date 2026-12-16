"""DAG packing data-version proofs and bound source inspection, not timing."""

from dataclasses import replace
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.graph import _dependency_plan
from aks.graph_preparation import (_GraphPreparationCall as Call, _GraphPreparationUse as Use,
    _inspect_graph_preparations, _plan_graph_preparations)
from test_auto_schedule import TARGET
import test_group
from test_group import array_at
from test_sequence import FUNCTION


def dependency(count, pairs=()):
    return _dependency_plan(count, {pair: {'explicit'} for pair in pairs})


def ancestors(plan):
    result = [set() for _ in range(plan.count)]
    for stage in plan.stages:
        for i in stage:
            for edge in plan.edges:
                if edge.target == i:
                    result[i].update((edge.source, *result[edge.source]))
    return result


class GraphPreparationLayoutTests(unittest.TestCase):
    def test_compaction_keeps_overlap_offsets_and_removes_shared_holes(self):
        allocations = ((0, 128, True), (128, 80, False), (192, 80, False),
                       (384, 64, True), (512, 0, False))
        calls = (Call(512, (Use('shared', 128, buffer=0), Use('local0', 64, buffer=384)),
                      allocations=allocations),
                 Call(512, (Use('shared', 128, buffer=0), Use('local1', 64, buffer=384)),
                      allocations=allocations))
        layout = _plan_graph_preparations(calls, dependency(2))
        self.assertEqual(layout.workspace_bytes, 640)
        self.assertEqual(layout.private_offsets, (128, 384))
        for i, start in enumerate((128, 384)):
            mapping = dict(layout.private_mappings[i])
            self.assertEqual(mapping, {0: 0, 128: start, 192: start+64,
                                       384: start+192, 512: 0})
        self.assertEqual(layout.to_dict()['version'], 2)
        self.assertEqual(layout.saved_preparation_executions, 1)

    def test_all_shared_and_mixed_legacy_facts(self):
        exact = Call(128, (Use('shared', 128, buffer=0),), allocations=((0, 128, True),))
        compact = _plan_graph_preparations((exact, exact), dependency(2))
        self.assertEqual(compact.workspace_bytes, 128)
        self.assertEqual(compact.private_mappings, (((0, 0),), ((0, 0),)))
        legacy = Call(128, (Use('shared', 128),))
        mixed = _plan_graph_preparations((exact, legacy), dependency(2))
        self.assertEqual(mixed.workspace_bytes, 256)
        self.assertEqual(mixed.private_mappings, (((0, 0),), None))

    def test_reject_incomplete_overlapping_or_out_of_bounds_extents(self):
        for allocations in ((), ((0, 64, False),), ((0, 129, True),),
                            ((False, 64, True),), ((0, 64, 1),),
                            ((0, 64, True), (32, 64, False))):
            with self.assertRaises(ValueError):
                Call(128, (Use('a', 64, buffer=0),), allocations=allocations)
        with self.assertRaises(ValueError):
            Use('a', 64, buffer=-1)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            Call(64, (Use('a', 64, buffer=0), Use('b', 64, buffer=0)),
                 allocations=((0, 64, True),))

    def test_interval_compactor_preserves_aliasing_alignment_and_extent(self):
        from aks.preparation import _compact_private_allocations
        rng = random.Random(2941)
        for _ in range(100):
            allocations = tuple((rng.randrange(16)*8, rng.randrange(1, 80), False)
                                for _ in range(rng.randrange(1, 16)))
            mapping, end = _compact_private_allocations(allocations, 192)
            for a, size, _ in allocations:
                self.assertEqual(a % 64, mapping[a] % 64)
                self.assertGreaterEqual(mapping[a], 192)
                self.assertLessEqual(mapping[a]+size, end)
                for b, other_size, _ in allocations:
                    before = max(a, b) < min(a+size, b+other_size)
                    after = max(mapping[a], mapping[b]) < min(mapping[a]+size, mapping[b]+other_size)
                    self.assertEqual(before, after)
                    if before:
                        self.assertEqual(mapping[a]-mapping[b], a-b)

    def test_shared_producer_waits_for_checked_effect(self):
        calls = (Call(0, has_checks=True), Call(64, (Use('a', 64),)), Call(64, (Use('a', 64),)))
        layout = _plan_graph_preparations(calls, dependency(3, ((0, 1), (0, 2))))
        self.assertEqual(layout.groups[0].guards, (0,))
        indices = {node: i for i, node in enumerate(layout.nodes)}
        self.assertIn(indices['call', 0], ancestors(layout.dependencies)[indices['prepare', 0]])
        self.assertEqual(layout.to_dict()['groups'][0]['guards'], (0,))

    def test_different_check_histories_do_not_share_or_introduce_cycles(self):
        calls = (Call(0, has_checks=True), Call(64, (Use('a', 64),)),
                 Call(0, has_checks=True), Call(64, (Use('a', 64),)), Call(64, (Use('a', 64),)))
        layout = _plan_graph_preparations(calls, dependency(5, ((0, 1), (1, 2), (2, 3), (2, 4))))
        self.assertEqual(len(layout.groups), 1)
        self.assertEqual(layout.groups[0].consumers, ((3, 0), (4, 0)))
        self.assertEqual(layout.groups[0].guards, (0, 2))
        calls = (Call(64, (Use('a', 64),), has_checks=True), Call(64, (Use('a', 64),)))
        self.assertFalse(_plan_graph_preparations(calls, dependency(2, ((0, 1),))).groups)

    def test_shared_inputs_preserve_independent_branches(self):
        calls = (Call(1024, (Use('left', 64), Use('shared', 128))),
                 Call(768, (Use('right', 64), Use('shared', 128))))
        layout = _plan_graph_preparations(calls, dependency(2))
        self.assertEqual(len(layout.groups), 1)
        self.assertEqual(layout.groups[0].consumers, ((0, 1), (1, 1)))
        self.assertEqual(layout.private_offsets, (128, 1152))
        self.assertEqual(layout.workspace_bytes, 1920)
        self.assertEqual(layout.saved_preparation_executions, 1)
        self.assertEqual(layout.dependencies.stages, ((0,), (1, 2)))

    def test_unrelated_prerequisite_does_not_delay_other_reader(self):
        calls = (Call(0), Call(64, (Use('a', 64),)), Call(64, (Use('a', 64),)))
        layout = _plan_graph_preparations(calls, dependency(3, ((0, 1),)))
        reach = ancestors(layout.dependencies)
        indices = {node: i for i, node in enumerate(layout.nodes)}
        self.assertNotIn(indices['call', 0], reach[indices['call', 2]])
        self.assertNotIn(indices['call', 0], reach[indices['prepare', 0]])

    def test_writes_split_versions_and_producers_wait_for_data(self):
        calls = (Call(64, (Use('a', 64, (2,)),)), Call(64, (Use('a', 64, (2,)),)), Call(0),
                 Call(64, (Use('a', 64, (2,)),)), Call(64, (Use('a', 64, (2,)),)))
        layout = _plan_graph_preparations(calls, dependency(5, ((0, 2), (1, 2), (2, 3), (2, 4))))
        self.assertEqual([g.epoch for g in layout.groups], [(), (2,)])
        self.assertEqual([g.consumers for g in layout.groups], [((0, 0), (1, 0)), ((3, 0), (4, 0))])
        reach = ancestors(layout.dependencies)
        indices = {node: i for i, node in enumerate(layout.nodes)}
        self.assertIn(indices['call', 2], reach[indices['prepare', 1]])
        with self.assertRaisesRegex(ValueError, 'not ordered'):
            _plan_graph_preparations(calls, dependency(5))

    def test_reverse_explicit_edges_select_topological_source(self):
        calls = (Call(64, (Use('a', 64),)),)*3
        layout = _plan_graph_preparations(calls, dependency(3, ((2, 1), (1, 0))))
        self.assertEqual(layout.groups[0].source, (2, 0))
        self.assertEqual(layout.nodes, (('prepare', 0), ('call', 2), ('call', 1), ('call', 0)))

    def test_empty_and_unique_regions_do_not_allocate(self):
        for calls in ((), (Call(0, (Use('a', 0),)),)*2,
                      (Call(64, (Use('a', 64),)), Call(64, (Use('b', 64),)))):
            layout = _plan_graph_preparations(calls, dependency(len(calls)))
            self.assertFalse(layout.groups)
            self.assertEqual(layout.workspace_bytes, 0)
            self.assertEqual(layout.private_offsets, (None,)*len(calls))

    def test_reject_invalid_facts(self):
        for args in (('', 1), ('a', -1), ('a', True), ('a', 1, (1, 0)), ('a', 1, (True,))):
            with self.assertRaises(ValueError): Use(*args)
        with self.assertRaises(ValueError): Call(1, (Use('a', 2),))
        with self.assertRaisesRegex(ValueError, 'outside'):
            _plan_graph_preparations((Call(1, (Use('a', 1, (1,)),)),), dependency(1))
        with self.assertRaisesRegex(ValueError, 'noncanonical'):
            _plan_graph_preparations((Call(1),), replace(dependency(1), stages=()))

    def test_random_data_versions_preserve_original_reachability(self):
        rng = random.Random(884)
        for _ in range(250):
            count = rng.randrange(1, 24)
            reads = [rng.randrange(4) for _ in range(count)]
            writes = [rng.choice((None, None, 0, 1, 2, 3)) for _ in range(count)]
            pairs = set()
            for i in range(count):
                for j in range(i+1, count):
                    if writes[i] == reads[j] or reads[i] == writes[j] or (writes[i] is not None and writes[i] == writes[j]):
                        pairs.add((i, j))
                    if rng.random() < .03:
                        pairs.add((i, j))
            calls = tuple(Call(128, (Use(str(read), 64,
                tuple(i for i, write in enumerate(writes) if write == read)),)) for read in reads)
            before = dependency(count, pairs)
            layout = _plan_graph_preparations(calls, before)
            old, new = ancestors(before), ancestors(layout.dependencies)
            indices = {node: i for i, node in enumerate(layout.nodes)}
            for target in range(count):
                self.assertEqual(old[target], {source for source in range(count)
                    if indices['call', source] in new[indices['call', target]]})
            for group in layout.groups:
                for reader, _ in group.consumers:
                    self.assertEqual(group.epoch, tuple(i for i in range(reader) if writes[i] == reads[reader]))
            spans = [(g.offset, g.offset+g.size, indices['prepare', i],
                      {indices['call', c] for c, _ in g.consumers}) for i, g in enumerate(layout.groups)]
            spans += [(offset, offset+calls[i].workspace_bytes, indices['call', i], {indices['call', i]})
                      for i, offset in enumerate(layout.private_offsets) if offset is not None]
            self.assertTrue(all(stop <= layout.workspace_bytes and start % 64 == 0
                                for start, stop, _, _ in spans))
            for i, (a, b, start, ends) in enumerate(spans):
                for c, d, other, finishes in spans[i+1:]:
                    if max(a, c) < min(b, d):
                        self.assertTrue(ends <= new[other] or finishes <= new[start])


class GraphPreparationInspectionTests(unittest.TestCase):
    def setUp(self):
        fixture = test_group.GroupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.compiler, self.pool = fixture, fixture.compiler, fixture.pool
        self.pool.compiler = self.compiler

    def call(self, a, b, backend='llvm', names=('a', 'b')):
        kernel = Kernel('shared_input', input_tensor(names[0], a.shape) @ input_tensor(names[1], b.shape))
        schedule = Schedule(matrix_engine='sme', output_layout='strided')
        executable = self.compiler.build(kernel, schedule=schedule, backend=backend, target=TARGET)
        _, _, metadata = self.compiler._source(kernel, backend, schedule, TARGET)
        executable.metadata = dict(metadata=metadata)
        return executable.prepare(**dict(zip(names, (a, b))))

    def test_bound_views_names_and_relocated_inputs(self):
        records = []
        for backend in ('llvm', 'c'):
            for _ in range(2):
                a = np.ones((3, 5), 'f4')[:, ::-1]
                b = np.ones((5, 7), 'f4')[:, ::-1]
                calls = (self.call(a, b, backend), self.call(a, b, backend, ('operand_0', 'other')))
                graph = self.pool.prepare_graph(calls)
                with patch('subprocess.run', side_effect=AssertionError('inspection compiled')):
                    layout, programs = _inspect_graph_preparations(graph)
                self.assertEqual(len(layout.groups), 2)
                self.assertEqual(layout.saved_preparation_executions, 2)
                self.assertEqual(set(programs), {0, 1})
                self.assertEqual(layout.dependencies.stages, ((0, 1), (2, 3)))
                self.assertTrue(layout.private_mappings)
                old_bytes = sum((g.size+63)//64*64 for g in layout.groups)
                old_bytes += sum((c.workspace.nbytes+63)//64*64 for c in calls)
                self.assertLess(layout.workspace_bytes, old_bytes)
                records.append(layout.to_dict())
        self.assertTrue(all(record == records[0] for record in records))

    def test_equal_contents_are_not_the_same_input(self):
        a, b = np.ones((3, 5), 'f4'), np.ones((5, 7), 'f4')
        first = self.call(a, b)
        graph = self.pool.prepare_graph((first, self.call(a.copy(), b.copy())))
        self.assertFalse(_inspect_graph_preparations(graph)[0].groups)
        a.shape = (5, 3)
        with self.assertRaisesRegex(ValueError, 'metadata'):
            _inspect_graph_preparations(graph)

    def test_repeated_kernel_lowers_once_but_checks_each_binding(self):
        a, b = np.ones((3, 5), 'f4'), np.ones((5, 7), 'f4')[:, ::-1]
        calls = tuple(self.call(a.copy(), b) for _ in range(4))
        graph = self.pool.prepare_graph(calls)
        with patch.object(self.compiler, '_source', wraps=self.compiler._source) as source:
            layout, programs = _inspect_graph_preparations(graph)
            self.assertEqual(source.call_count, 1)
        self.assertTrue(all(programs[i][0] is programs[0][0] for i in programs))
        self.assertEqual(len(layout.groups), 1)
        self.assertEqual(len(layout.groups[0].consumers), 4)
        calls[-1].executable.metadata['metadata']['source_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'current compiler'):
            _inspect_graph_preparations(graph)

    def test_inspection_cache_is_local_and_separates_backends(self):
        a, b = np.ones((3, 5), 'f4'), np.ones((5, 7), 'f4')
        calls = (self.call(a, b, 'llvm'), self.call(a, b, 'c'), self.call(a, b, 'llvm'))
        graph = self.pool.prepare_graph(calls)
        with patch.object(self.compiler, '_source', wraps=self.compiler._source) as source:
            before, _ = _inspect_graph_preparations(graph)
            self.assertEqual(source.call_count, 2)
            after, _ = _inspect_graph_preparations(graph)
            self.assertEqual(source.call_count, 4)
        self.assertEqual(before, after)

    def test_equal_semantics_keep_distinct_source_locations(self):
        import json
        from test_source_maps import source_mapped_matmul
        original = source_mapped_matmul.trace(input_tensor('x', (17, 19)), input_tensor('rhs', (19, 33)))
        record = original.to_dict()
        record['source_map']['locations'][0]['line'] += 1
        changed = Kernel.from_json(json.dumps(record))
        self.assertEqual(original.digest, changed.digest)
        schedule = Schedule(matrix_engine='sme', output_layout='strided')
        calls = []
        for kernel in (original, changed):
            exe = self.compiler.build(kernel, schedule=schedule, backend='llvm', target=TARGET)
            _, _, metadata = self.compiler._source(kernel, 'llvm', schedule, TARGET)
            exe.metadata = dict(metadata=metadata)
            calls.append(exe.prepare(x=np.ones((17, 19), 'f4'), rhs=np.ones((19, 33), 'f4')))
        graph = self.pool.prepare_graph(calls)
        with patch.object(self.compiler, '_source', wraps=self.compiler._source) as source:
            _, programs = _inspect_graph_preparations(graph)
            self.assertEqual(source.call_count, 2)
        self.assertNotEqual(programs[0][0].kernel.source_map, programs[1][0].kernel.source_map)

    def test_inplace_writer_splits_input_versions(self):
        a, b = np.ones((3, 5), 'f4'), np.ones((5, 7), 'f4')[:, ::-1]
        before = (self.call(a, b), self.call(a, b))
        kernel = Kernel('modify', input_tensor('x', b.shape)+1)
        writer = self.compiler.build(kernel, schedule=Schedule(output_layout='strided'),
                                     backend='llvm', target=TARGET).prepare(x=b, outputs=(b,))
        graph = self.pool.prepare_graph((*before, writer, self.call(a, b), self.call(a, b)))
        layout, _ = _inspect_graph_preparations(graph)
        self.assertEqual(sorted((len(g.consumers), g.epoch) for g in layout.groups), [(2, ()), (2, (2,)), (4, ())])

    def test_direct_rhs_has_no_shared_task(self):
        a, b = np.ones((3, 5), 'f4'), np.ones((5, 7), 'f4')
        graph = self.pool.prepare_graph(tuple(self.call(a.copy(), b) for _ in range(4)))
        layout, _ = _inspect_graph_preparations(graph)
        self.assertFalse(layout.groups)
        self.assertEqual(layout.nodes, tuple(('call', i) for i in range(4)))

    def test_changed_source_and_missing_compiler_rejected(self):
        call = self.call(np.ones((3, 5), 'f4'), np.ones((5, 7), 'f4'))
        graph = self.pool.prepare_graph((call,))
        call.executable.metadata['metadata']['source_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'current compiler'):
            _inspect_graph_preparations(graph)
        self.pool.compiler = None
        with self.assertRaisesRegex(ValueError, 'requires a compiler'):
            _inspect_graph_preparations(graph)

    def test_native_writer_fixture_uses_legal_sve_tile(self):
        from test_graph_preparation_native import writer_schedule
        kernel = Kernel('modify_shared', input_tensor('x', (19, 33))+1)
        with patch('subprocess.run', side_effect=AssertionError('inspection compiled')):
            for backend in ('llvm', 'c'):
                estimate = self.compiler.inspect(kernel, backend=backend, target=TARGET, schedule=writer_schedule(TARGET))
                self.assertGreater(estimate.task_count, 1)


class GraphPreparationExecutionTests(unittest.TestCase):
    call = GraphPreparationInspectionTests.call

    def setUp(self):
        GraphPreparationInspectionTests.setUp(self)
        from test_ready_graph import ReadyGraphTests
        ready = ReadyGraphTests()
        self.addCleanup(ready.doCleanups)
        _, pool, self.state, _, _ = ready.fixture()
        for name in ('aks_graph_create', 'aks_pool_run_graph', 'aks_graph_destroy'):
            setattr(self.pool._handle, name, getattr(pool._handle, name))
        self.events, self.saved, self.errors, self.sources = [], {}, [], []
        self.failure = None

    def prepare(self, plan, **options):
        owner = self
        groups = {(call, region): (index, group) for index, group in enumerate(plan._layout.groups)
                  for call, region in group.consumers}

        class Binary:
            def __init__(self, spec, library, metadata):
                self.kernel, self.library, self.metadata = spec.program.kernel, Path(library), metadata
                self.workspace_bytes = spec.program.workspace_bytes
                self._check_target = lambda current=None: None
                if spec.role == 'prepare':
                    self._preparation_inputs = tuple(metadata['metadata']['preparation_inputs'])

                def execute(inputs, outputs, strides, workspace):
                    try:
                        owner.events.append((spec.role, spec.task, spec.region))
                        if owner.failure == spec.role:
                            return 29
                        values, offset = {}, 0
                        for i, node in enumerate(self.kernel.inputs):
                            steps = tuple(strides[offset+j]*np.dtype(node.dtype.numpy_name).itemsize
                                          for j in range(len(node.shape)))
                            values[node.attr('name')] = array_at(inputs[i], node.shape, node.dtype.numpy_name, steps)
                            offset += len(node.shape)
                        if spec.role == 'prepare':
                            group_index, _ = groups[spec.task, spec.region]
                            owner.saved[workspace, group_index] = tuple(
                                values[self.kernel.inputs[i].attr('name')].copy() for i in self._preparation_inputs)
                        else:
                            from aks.ir import Kernel
                            original, _ = plan._programs[spec.task]
                            for region_index, region in enumerate(original.preparations):
                                if (spec.task, region_index) not in groups:
                                    continue
                                group_index, _ = groups[spec.task, region_index]
                                names = [n.attr('name') for n in original.kernel.inputs
                                         if n in Kernel('operand', region.operand).inputs]
                                values.update(zip(names, owner.saved[workspace, group_index]))
                            expected = self.kernel.interpret(**values)
                            for i, (node, value) in enumerate(zip(self.kernel.outputs, expected)):
                                steps = tuple(strides[offset+j]*np.dtype(node.dtype.numpy_name).itemsize
                                              for j in range(len(node.shape)))
                                offset += len(node.shape)
                                array_at(outputs[i], node.shape, node.dtype.numpy_name, steps)[...] = value
                        return 0
                    except Exception as error:
                        owner.errors.append(error)
                        return 31
                self._call = FUNCTION(execute)

        def build(source, backend, metadata):
            owner.sources.append((source, backend))
            if backend == 'llvm':
                import llvmlite.binding as llvm
                llvm.parse_assembly(source).verify()
            return 'stage.so', dict(metadata=metadata)

        with patch.object(self.compiler, '_build_artifact', side_effect=build), \
                patch('aks.shared_launch._StageBinary', Binary):
            return plan.prepare(**options)

    def test_shared_dag_replay_and_original_lock(self):
        for backend in ('llvm', 'c'):
            a = np.arange(15, dtype='f4').reshape(3, 5)[:, ::-1]
            b = np.arange(35, dtype='f4').reshape(5, 7)[:, ::-1]
            original = self.pool.prepare_graph((self.call(a, b, backend), self.call(a, b, backend)))
            plan = original.inspect_preparations()
            optimized = self.prepare(plan)
            self.assertEqual(optimized.dependency_plan.stages, ((0, 1), (2, 3)))
            for _ in range(3):
                self.events.clear()
                optimized.preparation_workspace.fill(0xA5)
                self.saved.clear()
                result = optimized()
                self.assertIs(result, original.outputs)
                for outputs in result:
                    np.testing.assert_allclose(outputs[0], a@b, rtol=1e-6)
                self.assertEqual([e[0] for e in self.events].count('prepare'), 2)
                self.assertEqual([e[0] for e in self.events].count('compute'), 2)
                a *= .5
                b += .25
            with original._claim_all(), self.assertRaises(RuntimeError):
                optimized()
            self.assertFalse(self.errors)

    def test_writer_epochs_and_explicit_reverse_order(self):
        a, b = np.ones((3, 5), 'f4'), np.ones((5, 7), 'f4')
        calls = (self.call(a, b), self.call(a, b))
        graph = self.pool.prepare_graph(calls, dependencies=((1, 0),))
        optimized = self.prepare(graph.inspect_preparations())
        optimized()
        self.assertEqual([e[1] for e in self.events if e[0] == 'compute'], [1, 0])
        kernel = Kernel('modify', input_tensor('x', b.shape)+1)
        writer = self.compiler.build(kernel, schedule=Schedule(), backend='llvm', target=TARGET).prepare(x=b, outputs=(b,))
        graph = self.pool.prepare_graph((*calls, writer, self.call(a, b), self.call(a, b)))
        optimized = self.prepare(graph.inspect_preparations())
        results = optimized()
        np.testing.assert_array_equal(results[0][0], 5)
        np.testing.assert_array_equal(results[1][0], 5)
        np.testing.assert_array_equal(results[3][0], 10)
        np.testing.assert_array_equal(results[4][0], 10)
        self.assertFalse(self.errors)

    def test_workspace_metadata_failures_and_composition_adapter(self):
        from aks.composition import PreparedComposition
        from aks.pool import PoolError
        a, b = np.ones((3, 5), 'f4'), np.ones((5, 7), 'f4')
        graph = self.pool.prepare_graph((self.call(a, b), self.call(a, b)))
        plan = graph.inspect_preparations()
        with patch.object(self.compiler, '_build_artifact', side_effect=AssertionError('premature build')):
            with self.assertRaisesRegex(ValueError, 'workspace_limit'):
                plan.prepare(workspace_limit=plan.workspace_bytes-1)
            with self.assertRaisesRegex(ValueError, 'aligned'):
                plan.prepare(workspace=np.empty(plan.workspace_bytes-1, 'u1'))
            with self.assertRaisesRegex(ValueError, 'one submission'):
                graph.inspect_preparations(write_scope='loop')
        optimized = self.prepare(plan)
        self.failure = 'prepare'
        with self.assertRaises(PoolError):
            optimized()
        self.failure = None
        optimized()
        a.shape = (5, 3)
        with self.assertRaisesRegex(ValueError, 'metadata'):
            optimized()
        a.shape = (3, 5)
        optimized()
        composition = PreparedComposition(graph, tuple(out[0] for out in graph.outputs))
        with patch.object(type(plan), 'prepare', return_value=optimized):
            reused = composition.reuse_preparations()
        self.assertIs(reused.outputs, composition.outputs)
        reused()


if __name__ == '__main__':
    unittest.main()
