"""Horizontal output reuse with bounded scratch and preserved alias/effect rules."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.output_fusion import output_cache_nodes, output_groups
from aks.transforms import common_subexpressions
from test_atomic_memory import HAVE_LLVM, host_function
from test_loop_invariants import program_for
from test_source_memory import invoke_program
from test_sve_exp import instructions


def separate(outputs, *args):
    return tuple(((index, output),) for index, output in enumerate(outputs))


def traversals(block):
    return sum(1 if i.op == 'for' else traversals(i.body) for i in block)


def graph_for(shape=(3, 67), operation='exp', count=2, control=False):
    x = input_tensor('x', shape)
    shared = getattr(x * .125 + 1, operation)()
    outputs = tuple(x + float(i + 1) if control else shared * float(i + 1) + float(i)
                    for i in range(count))
    return Kernel('shared_output_' + operation, outputs)


class OutputFusionTests(unittest.TestCase):
    def test_selection_adjacency_effect_layout_and_register_budgets(self):
        x = input_tensor('x', (19,))
        shared = x.exp()
        graph = common_subexpressions(Kernel('adjacent', (shared + 1, shared + 2, x + 3, shared + 4)))
        self.assertEqual([len(g) for g in output_groups(graph.outputs, {})], [2, 1, 1])
        many = common_subexpressions(graph_for(count=19))
        self.assertEqual([len(g) for g in output_groups(many.outputs, {})], [8, 8, 3])
        parts = [input_tensor('x' + str(i), (19,)).exp() for i in range(17)]
        a, b = parts[0], parts[0] * 2
        for item in parts[1:]:
            a, b = a + item, b + item * 2
        pressured = common_subexpressions(Kernel('register_budget', (a, b)))
        self.assertEqual([len(g) for g in output_groups(pressured.outputs, {})], [1, 1])
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        token = assertion(as_tensor(0, 'i32'), as_tensor(True, 'bool'), 'check', 'output-test')
        unsafe = [after(token, shared), shared[::-1], shared.reshape((1, 19))]
        for output in unsafe:
            graph = common_subexpressions(Kernel('separate', (shared, output)))
            self.assertEqual([len(g) for g in output_groups(graph.outputs, {})], [1, 1])

    def test_expensive_shared_frontier_can_use_half_register_file(self):
        parts = [input_tensor('x' + str(i), (19,)) ** 1.25 for i in range(9)]
        first, second = parts[0], parts[0] * 2
        for part in parts[1:]:
            first, second = first + part, second + part * 2
        graph = common_subexpressions(Kernel('costly_frontier', (first, second)))
        self.assertEqual([len(g) for g in output_groups(graph.outputs, {})], [2])

    def test_shared_traversal_both_engines_without_additional_workspace(self):
        for shape in ((), (0,), (1,), (19,), (3, 67), (2, 3, 131)):
            for engine in ('scalar', 'sve'):
                for operation in ('exp', 'log', 'tanh'):
                    graph = graph_for(shape, operation)
                    candidate = program_for(graph, engine)
                    with patch('aks.output_fusion.output_groups', separate):
                        baseline = program_for(graph, engine)
                    self.assertEqual(candidate.workspace_bytes, baseline.workspace_bytes)
                    if np.prod(shape) != 0:
                        self.assertGreater(traversals(candidate.body), 0)
                        self.assertEqual(traversals(baseline.body), 2 * traversals(candidate.body))
                    emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (VectorCEmitter, VectorLLVMEmitter)
                    for emitter in emitters:
                        emitter().emit(candidate)

    def test_sve_blocks_finish_contiguous_stores_before_switching_outputs(self):
        from aks.arm import lower_sve
        from aks import Target
        for operation in ('exp', 'log', 'tanh'):
            for bits in (128, 256, 512, 2048):
                lanes = bits // 32
                graph = graph_for((3, 8 * lanes + 1), operation, count=4)
                target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
                for vectors in (1, 4):
                    program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(2, vectors * lanes, 1)), target)
                    stores = [i.attrs['output'] for i in instructions(program.body) if i.op == 'arm_store']
                    self.assertEqual(stores[:16], [output for output in range(4) for _ in range(4)])
                    for emitter in (VectorCEmitter, VectorLLVMEmitter):
                        emitter().emit(program)

    def test_unshared_checks_and_strategy_mismatches_keep_source(self):
        from aks.arm import lower_sve
        from aks import Target
        x = input_tensor('x', (3, 131))
        shared = x * .125
        graphs = [graph_for(control=True), Kernel('different_anchors', (shared.exp(), shared.log()))]
        for graph in graphs:
            schedule = Schedule(matrix_engine='sve', tile=(2, 64, 1))
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
            candidate = lower_sve(graph, schedule, target)
            with patch('aks.output_fusion.output_groups', separate):
                baseline = lower_sve(graph, schedule, target)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(candidate), emitter().emit(baseline))

    def test_cheap_shared_expressions_keep_original_lowering(self):
        x = input_tensor('x', (3, 1031))
        shared = x * .125 + 1
        for root in (shared, shared.sqrt(), shared / (x + 2)):
            graph = Kernel('cheap_sharing', (root + 1, root * 2))
            for engine in ('scalar', 'sve'):
                candidate = program_for(graph, engine)
                with patch('aks.output_fusion.output_groups', separate):
                    baseline = program_for(graph, engine)
                self.assertEqual(candidate.workspace_bytes, baseline.workspace_bytes)
                emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (VectorCEmitter, VectorLLVMEmitter)
                for emitter in emitters:
                    self.assertEqual(emitter().emit(candidate), emitter().emit(baseline))

    @patch('aks.sve_affine_reads.eligible', return_value=False)
    def test_wide_broadcast_cache_mismatch_preserves_separate_outputs(self, _eligible):
        x = input_tensor('x', (1, 1031))
        y = input_tensor('y', (3, 1031))
        shared = x.tanh()
        graph = Kernel('broadcast_frontier', (shared + y, shared * y))
        candidate = program_for(graph, 'sve')
        with patch('aks.output_fusion.output_groups', separate):
            baseline = program_for(graph, 'sve')
        self.assertEqual(candidate.workspace_bytes, baseline.workspace_bytes)
        for emitter in (VectorCEmitter, VectorLLVMEmitter):
            self.assertEqual(emitter().emit(candidate), emitter().emit(baseline))

    def test_blocked_mixed_outputs_retain_typed_stores(self):
        x = input_tensor('x', (3, 67))
        shared = x.tanh()
        graph = Kernel('typed_stores', (shared, shared > 0, shared.cast('f16'), shared.cast('bf16')))
        program = program_for(graph, 'sve')
        expected = {0: 'arm_store', 1: 'arm_store_bool', 2: 'arm_store_half', 3: 'arm_store_bfloat'}
        stores = [i for i in instructions(program.body) if i.op.startswith('arm_store')]
        self.assertEqual({i.attrs['output'] for i in stores}, set(expected))
        for store in stores:
            self.assertEqual(store.op, expected[store.attrs['output']])
        for emitter in (VectorCEmitter, VectorLLVMEmitter):
            emitter().emit(program)

    @patch('aks.sve_affine_reads.eligible', return_value=False)
    def test_tile_cache_frontier_and_shared_bounded_workspace(self, _eligible):
        from aks.arm import lower_sve
        from aks import Target
        for bits in (128, 256, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = Schedule(matrix_engine='sve', tile=(2, bits // 8, 1))
            for width in (1024, 1031, 8193):
                graph = graph_for((3, width), count=19)
                candidate = lower_sve(graph, schedule, target)
                with patch('aks.output_fusion.output_groups', separate):
                    baseline = lower_sve(graph, schedule, target)
                self.assertEqual(candidate.workspace_bytes, baseline.workspace_bytes + 4096)
                for emitter in (VectorCEmitter, VectorLLVMEmitter):
                    emitter().emit(candidate)
        x = input_tensor('x', (3, 1031))
        inner = x.log()
        outer = inner.exp()
        graph = common_subexpressions(Kernel('frontier', (outer + 1, outer + 2, inner, inner * 3)))
        selected = output_cache_nodes(tuple(enumerate(graph.outputs)), {})
        self.assertEqual({node.op for node in selected}, {'exp', 'log'})
        for reuse in (False, True):
            program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(2, 16, 1),
                                                workspace_reuse=reuse),
                                Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                emitter().emit(program)
        five = [getattr(x + float(i + 1), 'exp')() for i in range(5)]
        total = five[0]
        for value in five[1:]:
            total = total + value
        graph = common_subexpressions(Kernel('too_many_caches', (total, total * 2)))
        self.assertEqual(output_cache_nodes(tuple(enumerate(graph.outputs)), {}), ())

    @patch('aks.sve_affine_reads.eligible', return_value=False)
    def test_cached_exp_producer_preserves_grouped_math_and_masked_tail(self, _eligible):
        from aks.arm import lower_sve
        from aks import Target
        for bits in (128, 256, 512, 2048):
            lanes = bits // 32
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for vectors in (1, 2, 3, 4):
                for operation in ('exp', 'log', 'tanh'):
                    graph = graph_for((3, 1031), operation, count=4)
                    program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(2, vectors * lanes, 1),
                                                         workspace_reuse=True), target)
                    groups = [i for i in instructions(program.body) if i.attrs.get('math_group') == 'exp-fast']
                    self.assertEqual(len(groups), int(operation == 'exp' and vectors > 1))
                    for group in groups:
                        self.assertEqual(sum(i.op == 'arm_fexpa' for i in instructions(group.body)), 4)
                        self.assertEqual(sum(i.op == 'arm_workspace_store' for i in instructions(group.body)), 4)
                    self.assertTrue(any(i.op == 'arm_predicate' for i in instructions(program.body)))
                    for emitter in (VectorCEmitter, VectorLLVMEmitter):
                        emitter().emit(program)

    def test_cache_tiles_cover_non_power_of_two_vector_lengths(self):
        from aks import Target
        from aks.sve_reduction import SVEReductionLowerer
        for bits in range(128, 2049, 128):
            lanes = bits // 32
            width = 1024 // (4 * lanes) * (4 * lanes)
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for vectors in (1, 4):
                for columns in (1024, 1031, 2053):
                    graph = common_subexpressions(graph_for((1, columns)))
                    lowerer = SVEReductionLowerer(graph, Schedule(matrix_engine='sve',
                        tile=(1, vectors * lanes, 1)), target)
                    group = tuple(enumerate(lowerer.kernel.outputs))
                    body = lowerer.cached_outputs(group, output_cache_nodes(group, {}), 0)
                    tiles = body[0].body[0]
                    self.assertEqual(tiles.op, 'for')
                    self.assertEqual(tiles.attrs['extent'], (columns + width - 1) // width)
                    self.assertEqual(tiles.body[0].attrs['value'], width)
                    loops = [i for i in instructions(tiles.body) if i.op == 'for']
                    expected = [width // lanes] * 3
                    if vectors > 1:
                        expected.insert(0, width // (4 * lanes))
                    self.assertEqual([i.attrs['extent'] for i in loops], expected)
                    # The emitted step and every producer/consumer trip count
                    # must cover each column once, including the final tail.
                    covered = [tile * width + offset + lane
                               for tile in range(tiles.attrs['extent'])
                               for offset in range(0, width, lanes)
                               for lane in range(min(lanes, max(0, columns - tile * width - offset)))]
                    self.assertEqual(covered, list(range(columns)))
                    program = lowerer.lower()
                    for emitter in (VectorCEmitter, VectorLLVMEmitter):
                        emitter().emit(program)

    @patch('aks.sve_affine_reads.eligible', return_value=False)
    def test_tall_tiles_require_vector_aligned_rows_and_keep_small_paths(self, _eligible):
        from aks import Target
        from aks.arm import lower_sve
        for bits in (128, 384, 512, 768, 2048):
            lanes = bits // 32
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = Schedule(matrix_engine='sve', tile=(1, 4 * lanes, 1), workspace_reuse=True)
            for shape in ((67, lanes), (67, lanes + 1), (2, 17, 3 * lanes), (3, lanes)):
                graph = graph_for(shape, count=4)
                candidate = lower_sve(graph, schedule, target)
                with patch('aks.output_fusion.output_groups', separate):
                    baseline = lower_sve(graph, schedule, target)
                cached = np.prod(shape) >= 1024 and shape[-1] % lanes == 0
                self.assertEqual(candidate.workspace_bytes, baseline.workspace_bytes + (4096 if cached else 0))
                if cached:
                    rows = next(i for i in candidate.body if i.op == 'for')
                    self.assertEqual(rows.attrs['extent'], 1)
                for emitter in (VectorCEmitter, VectorLLVMEmitter):
                    emitter().emit(candidate)

    @unittest.skipUnless(HAVE_LLVM, 'host LLVM required')
    def test_host_special_values_broadcast_mixed_types_and_materialized_leaves(self):
        x, bias = input_tensor('x', (3, 19)), input_tensor('bias', (19,))
        shared = (x + bias).tanh()
        graphs = [Kernel('mixed', (shared, shared > 0, shared.cast('f64'))),
                  Kernel('reduction_leaf', (shared + x.sum(1, keepdims=True), shared * 2))]
        arrays = dict(x=np.resize(np.array([-.0, 0., -1., 2., np.inf, -np.inf, np.nan], 'f4'), (3, 19)),
                      bias=np.zeros(19, 'f4'))
        for graph in graphs:
            candidate = program_for(graph, 'scalar')
            with patch('aks.output_fusion.output_groups', separate):
                baseline = program_for(graph, 'scalar')
            with host_function(candidate, 'llvm') as fn, host_function(baseline, 'llvm') as old:
                for lowered, function in ((candidate, fn), (baseline, old)):
                    function.workspace_owner = np.empty((lowered.workspace_bytes + 7) // 8, 'f8')
                for shift in (0, 1, -2):
                    arrays['bias'].fill(shift)
                    status, outputs = invoke_program(fn, candidate.kernel, arrays)
                    previous, expected = invoke_program(old, baseline.kernel, arrays)
                    self.assertEqual((status, previous), (0, 0))
                    for actual, reference in zip(outputs, expected):
                        np.testing.assert_array_equal(actual, reference)
                        if actual.dtype.kind == 'f':
                            np.testing.assert_array_equal(np.signbit(actual[actual == 0]), np.signbit(reference[reference == 0]))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeOutputFusionTests(unittest.TestCase):
    @patch('aks.sve_affine_reads.eligible', return_value=False)
    def test_tall_cached_tiles_preserve_coordinates_broadcasts_and_replay(self, _eligible):
        from aks import OperatorBundle, export_bundle, CpuTopology
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        from aks.pool import NativePool
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary) / 'cache')
            for backend in ('llvm', 'c'):
                for case, shape in enumerate(((67, 16), (23, 48), (2, 17, 48))):
                    for vectors in (1, 4):
                        for operation in ('exp', 'log', 'tanh'):
                            x = input_tensor('x', shape)
                            bias = input_tensor('bias', shape[:-1] + (1,))
                            column = input_tensor('column', (shape[-1],))
                            shared = getattr(x * .125 + bias + column, operation)()
                            graph = Kernel('tall_cache', (shared, shared + 1, shared * 2))
                            schedule = Schedule(matrix_engine='sve', tile=(2, vectors * 16, 1),
                                                workspace_reuse=True)
                            with patch('aks.output_fusion.output_groups', separate):
                                baseline = compiler.build(graph, backend=backend, schedule=schedule)
                            candidate = compiler.build(graph, backend=backend, schedule=schedule)
                            self.assertEqual(candidate.workspace_bytes, baseline.workspace_bytes + 4096)
                            path = Path(temporary) / f'tall-{backend}-{case}-{vectors}-{operation}'
                            export_bundle(candidate, path)
                            with patch('subprocess.run', side_effect=AssertionError('AOT recompiled')):
                                candidate = OperatorBundle(path).load()
                            source = guarded_copy(np.linspace(-1, 1, np.prod(shape), dtype='f4').reshape(shape))
                            arrays = dict(x=source.array[..., ::-1],
                                bias=np.linspace(.5, 1, np.prod(shape[:-1]), dtype='f4').reshape(shape[:-1] + (1,)),
                                column=np.linspace(0, .25, shape[-1], dtype='f4'))
                            outputs = [guarded_empty(shape, 'f4') for _ in graph.outputs]
                            scratch = guarded_empty((candidate.workspace_bytes,), 'u1')
                            call = candidate.prepare(**arrays, outputs=tuple(o.array for o in outputs), workspace=scratch.array)
                            for special in (0., np.inf, -np.inf, np.nan):
                                arrays['x'][..., ::7] = special
                                arrays['bias'] *= .5
                                with np.errstate(all='ignore'):
                                    expected, original, actual = graph.interpret(**arrays), baseline(**arrays), call()
                                for value, before, reference in zip(actual, original, expected):
                                    np.testing.assert_array_equal(value, before)
                                    np.testing.assert_allclose(value, reference, rtol=4e-5, atol=4e-6)
                                for guard in (source, scratch, *outputs):
                                    guard.check()
                            print('TALL_CACHE_PASS', backend, shape, vectors, operation, flush=True)
            x = input_tensor('x', (67, 48))
            shared = (x + x.sum(1, keepdims=True)).tanh()
            graph = Kernel('tall_materialized_mixed', (shared, shared > 0, shared.cast('f16')))
            values = np.linspace(-.1, .1, 67 * 48, dtype='f4').reshape(67, 48)
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    executable = compiler.build(graph, backend=backend, pool=pool,
                        schedule=Schedule(matrix_engine='sve', tile=(2, 32, 1), threads=2,
                                          task_rows=33, output_layout='strided', workspace_reuse=True))
                    owners = [np.zeros((67, 96), dtype=n.dtype.numpy_name) for n in graph.outputs]
                    outputs = tuple(owner[:, ::-2] for owner in owners)
                    for result, wanted in zip(executable(x=values, outputs=outputs), graph.interpret(x=values)):
                        np.testing.assert_allclose(result.astype('f4'), wanted.astype('f4'), rtol=1e-3, atol=1e-5)
                    for owner in owners:
                        np.testing.assert_array_equal(owner[:, ::2], 0)

    @patch('aks.sve_affine_reads.eligible', return_value=False)
    def test_cached_tiles_tails_multiple_frontiers_replay_and_guards(self, _eligible):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary) / 'cache')
            for backend in ('llvm', 'c'):
                for vectors in (1, 3, 4):
                    for operation in ('exp', 'log', 'tanh'):
                        graph = graph_for((3, 1031), operation, count=4)
                        schedule = Schedule(matrix_engine='sve', tile=(2, vectors * 16, 1), workspace_reuse=True)
                        with patch('aks.output_fusion.output_groups', separate):
                            baseline = compiler.build(graph, backend=backend, schedule=schedule)
                        candidate = compiler.build(graph, backend=backend, schedule=schedule)
                        self.assertEqual(candidate.workspace_bytes, baseline.workspace_bytes + 4096)
                        path = Path(temporary) / f'cache-{backend}-{vectors}-{operation}'
                        export_bundle(candidate, path)
                        with patch('subprocess.run', side_effect=AssertionError('AOT recompiled')):
                            candidate = OperatorBundle(path).load()
                        source = guarded_copy(np.linspace(-10, 10, 3093, dtype='f4').reshape(3, 1031))
                        outputs = [guarded_empty((3, 1031), 'f4') for _ in graph.outputs]
                        scratch = guarded_empty((candidate.workspace_bytes,), 'u1')
                        call = candidate.prepare(x=source.array, outputs=tuple(o.array for o in outputs),
                                                 workspace=scratch.array)
                        for special in (-8., np.nan, np.inf, -np.inf, 720., -840.):
                            source.array[:, ::31] = special
                            with np.errstate(all='ignore'):
                                wanted, original, actual = graph.interpret(x=source.array), baseline(x=source.array), call()
                            for value, old, reference in zip(actual, original, wanted):
                                np.testing.assert_array_equal(value, old)
                                np.testing.assert_allclose(value, reference, rtol=4e-5, atol=4e-6)
                            for guard in (source, scratch, *outputs):
                                guard.check()
                x = input_tensor('x', (2, 1031))
                inner, other = x.log(), x.tanh()
                graph = Kernel('multiple_tile_caches', (inner + other, inner * other,
                    (inner + other).cast('f16'), (inner + other) > 0))
                executable = compiler.build(graph, backend=backend,
                    schedule=Schedule(matrix_engine='sve', tile=(2, 48, 1)))
                values = np.linspace(.01, 10, 2062, dtype='f4').reshape(2, 1031)[:, ::-1]
                for value, wanted in zip(executable(x=values), graph.interpret(x=values)):
                    np.testing.assert_allclose(value.astype('f4'), wanted.astype('f4'), rtol=1e-3, atol=1e-4)

    def test_mixed_types_strided_outputs_and_parallel_partition(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary) / 'cache')
            width = 1031
            x = input_tensor('x', (7, width))
            shared = (x * .125).tanh()
            floating = Kernel('typed_output_fusion', (shared, shared > 0, shared.cast('f16'), shared.cast('bf16')))
            i = input_tensor('x', (7, width), 'i32')
            shared_i = (i * 7) + 3
            integer = Kernel('integer_output_fusion', (shared_i, shared_i > 0, shared_i * 2, shared_i.cast('f32')))
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    for graph in (floating, integer):
                        schedule = Schedule(matrix_engine='sve', tile=(2, 32, 1), threads=2, task_rows=2,
                                            output_layout='strided')
                        executable = compiler.build(graph, backend=backend, schedule=schedule, pool=pool)
                        values = np.arange(7 * width, dtype=graph.inputs[0].dtype.numpy_name).reshape(7, width)[:, ::-1]
                        for sign in (1, -1):
                            arrays = dict(x=(values * sign)[:, ::-1])
                            owners = [np.zeros((7, 2 * width), dtype=node.dtype.numpy_name) for node in graph.outputs]
                            outputs = tuple(owner[:, ::-2] for owner in owners)
                            actual = executable(**arrays, outputs=outputs)
                            with np.errstate(all='ignore'):
                                expected = graph.interpret(**arrays)
                            for result, reference in zip(actual, expected):
                                if result.dtype.kind == 'b':
                                    np.testing.assert_array_equal(result, reference)
                                else:
                                    np.testing.assert_allclose(result.astype('f8'), reference.astype('f8'), rtol=1e-3, atol=1e-5)
                            for owner in owners:
                                np.testing.assert_array_equal(owner[:, ::2], 0)

    def test_engines_emitters_grouped_math_guards_replay_aot_and_aliases(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary) / 'cache')
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    for vectors in ((1,) if engine == 'scalar' else (1, 2, 4)):
                        schedule = Schedule(matrix_engine=engine, workspace_reuse=True,
                            tile=(2, 16 * vectors, 1) if engine == 'sve' else (16, 32, 32))
                        for operation in ('exp', 'log', 'tanh'):
                            graph = graph_for((3, 131), operation, count=4)
                            with patch('aks.output_fusion.output_groups', separate):
                                baseline = compiler.build(graph, backend=backend, schedule=schedule)
                            candidate = compiler.build(graph, backend=backend, schedule=schedule)
                            self.assertEqual(candidate.workspace_bytes, baseline.workspace_bytes)
                            path = Path(temporary) / f'{backend}-{engine}-{vectors}-{operation}'
                            export_bundle(candidate, path)
                            with patch('subprocess.run', side_effect=AssertionError('AOT recompiled')):
                                candidate = OperatorBundle(path).load()
                            source = guarded_copy(np.linspace(-1, 1, 393, dtype='f4').reshape(3, 131)[:, ::-1])
                            outputs = [guarded_empty((3, 131), 'f4') for _ in graph.outputs]
                            scratch = guarded_empty((candidate.workspace_bytes,), 'u1')
                            call = candidate.prepare(x=source.array, outputs=tuple(o.array for o in outputs), workspace=scratch.array)
                            for value in (0., np.inf, -np.inf, np.nan, 720., -840.):
                                source.array[:, ::17] = value
                                with np.errstate(all='ignore'):
                                    expected = graph.interpret(x=source.array)
                                    original, actual = baseline(x=source.array), call()
                                for result, before, reference in zip(actual, original, expected):
                                    np.testing.assert_array_equal(result, before)
                                    np.testing.assert_allclose(result, reference, rtol=4e-5, atol=4e-6)
                                for guard in (source, scratch, *outputs):
                                    guard.check()
                            with self.assertRaises(ValueError):
                                candidate.prepare(x=source.array, outputs=(source.array, *(o.array for o in outputs[1:])))
                            with self.assertRaises(ValueError):
                                candidate.prepare(x=source.array, outputs=(outputs[0].array,) * 4)


if __name__ == '__main__': unittest.main()
