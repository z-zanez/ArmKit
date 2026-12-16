"""Static mask peeling keeps recurrence, effects and shared preparation legal."""
import os
from pathlib import Path
import unittest
import numpy as np

from aks import Buffer, Kernel, arange, constant_table, for_loop, input_tensor, kernel, load_block, program_id, select, store_block
from aks.assertions import after, assertion, KernelAssertionError
from aks.control_flow import loop_key
from aks.ir import as_tensor
from aks.loop_peeling import peel


def recurrence(trips=10, rows=64, factor=128, bound=1153):
    x, w = input_tensor('x', (rows, 7)), input_tensor('w', (7, 129))
    state = input_tensor('state', (rows, 129))
    def body(i, value, left, right):
        return select(i*factor+arange(129) < bound, value*.5+left@right, as_tensor(-.125, 'f32'))
    return Kernel('masked_recurrence', for_loop(trips, state, body, captures=(x, w)))


def masked_projections(x: Buffer, w: Buffer, out: Buffer):
    first = program_id(0)*64
    left = load_block(x, (first, 0), (64, 17))
    value = load_block(out, (first, 0), (64, 129))*0
    for i in range(10):
        right = load_block(w, (i*17, 0), (17, 129))
        value = select(i*128+arange(129) < 1153, value*.5+left@right, 0.)
    store_block(out, (first, 0), value)


def readonly_projections(x: Buffer, w: Buffer, out: Buffer):
    first = program_id(0)*64
    left = load_block(x, (first, 0), (64, 17))
    value = constant_table((0.,)).broadcast_to((64, 129))
    for i in range(10):
        right = load_block(w, (i*17, 0), (17, 129))
        value = select(i*128+arange(129) < 1153, value*.5+left@right, 0.)
    store_block(out, (first, 0), value)


def scoped_projections(x: Buffer, w1: Buffer, w2: Buffer, out: Buffer):
    first = program_id(0)*64
    left = load_block(x, (first, 0), (64, 17))
    value = constant_table((0.,)).broadcast_to((64, 129))
    for i in range(3):
        right = load_block(w1, (0, 0), (17, 129))
        value = value*.5+left@right
    for j in range(3):
        other = load_block(w2, (0, 0), (17, 129))
        value = value*.25+left@other
    store_block(out, (first, 0), value)


class LoopPeelingTests(unittest.TestCase):
    def test_readonly_preparation_survives_two_loops(self):
        from aks.grid_context import grid_scope
        from aks.grid_shared_packing import plan, lower
        from aks.source_memory import buffer_input
        from test_auto_schedule import TARGET
        from test_region_sme_packed import schedule_for
        with grid_scope((3,)):
            graph = kernel(readonly_projections).trace(buffer_input('x', (192, 17), 'bf16'),
                buffer_input('w', (170, 129), 'bf16'), buffer_input('out', (192, 129)))
        changed = peel(graph)
        records = plan(changed, (3,))
        self.assertEqual(len(records), 2)
        self.assertEqual(sorted(r.trips for r in records), [1, 9])
        stages = lower(changed, schedule_for('bf16'), TARGET, (3,))
        self.assertIsNotNone(stages)
        self.assertEqual(len(stages.preparations), 2)

    def test_recurrence_roundtrip_and_idempotence(self):
        rng = np.random.default_rng(31103184)
        for trips in (9, 10, 11):
            original = recurrence(trips)
            changed = peel(original)
            data = {n.attr('name'): rng.normal(0, .1, n.shape).astype('f4') for n in original.inputs}
            np.testing.assert_array_equal(original.interpret(**data)[0], changed.interpret(**data)[0])
            self.assertEqual(peel(changed).to_json(), changed.to_json())
            restored = Kernel.from_json(changed.to_json())
            np.testing.assert_array_equal(changed.interpret(**data)[0], restored.interpret(**data)[0])
            loops = {loop_key(n) for n in changed.nodes if n.op == 'loop_result'}
            self.assertEqual(len(loops), 2 if trips == 10 else 1)

    def test_small_dynamic_wrapping_and_effectful_loops_stay_intact(self):
        for graph in (recurrence(rows=4), recurrence(input_tensor('trips', (), 'i32')),
                      recurrence(factor=1 << 30), recurrence(trips=0)):
            self.assertIs(peel(graph), graph)
        x = input_tensor('x', (64, 129))
        w = input_tensor('w', (129, 129))
        def body(i, s, matrix):
            token = assertion(as_tensor(0, 'i32'), i < 9, 'last', 'peeling')
            return after(token, select(i*128+arange(129) < 1153, s@matrix, 0.))
        graph = Kernel('effectful', for_loop(10, x, body, captures=(w,)))
        self.assertIs(peel(graph), graph)

    def test_named_region_keeps_its_scheduling_identity(self):
        from dataclasses import replace
        graph = recurrence()
        graph = Kernel(graph.name, replace(graph.outputs[0],
            attrs=(*graph.outputs[0].attrs, ('region_name', 'named_recurrence'))))
        self.assertIs(peel(graph), graph)

    def test_trip_count_effect_is_not_dropped(self):
        token = assertion(as_tensor(0, 'i32'), False, 'trip-count-failure', 'peeling')
        graph = recurrence(after(token, as_tensor(10, 'i32')))
        changed = peel(graph)
        self.assertEqual(len({loop_key(n) for n in changed.nodes if n.op == 'loop_result'}), 2)
        for candidate in (graph, changed):
            with self.assertRaisesRegex(KernelAssertionError, 'trip-count-failure'):
                candidate.interpret(**{n.attr('name'): np.zeros(n.shape, 'f4') for n in candidate.inputs})

    def test_mutable_source_cannot_be_hoisted_across_split_loops(self):
        from aks.grid_context import grid_scope
        from aks.grid_shared_packing import plan
        from aks.source_memory import buffer_input
        with grid_scope((3,)):
            graph = kernel(masked_projections).trace(buffer_input('x', (192, 17), 'bf16'),
                buffer_input('w', (170, 129), 'bf16'), buffer_input('out', (192, 129)))
        changed = peel(graph)
        self.assertEqual(len({loop_key(n) for n in changed.nodes if n.op == 'loop_result'}), 2)
        reasons = []
        self.assertEqual(plan(changed, (3,), diagnostics=reasons), ())
        self.assertIn('mutable input', reasons)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeLoopPeelingTests(unittest.TestCase):
    def test_shared_multiple_scopes_with_fresh_buffers(self):
        from aks import CpuTopology, bfloat16_dtype, jit
        from aks.grid_shared_launch import compile_shared_grid
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'multi-loop-shared')
        rng = np.random.default_rng(31103186)
        with NativePool(4, cpus=CpuTopology.host().select(4, policy='single-numa'), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                for dtype in (bfloat16_dtype(), np.dtype('f2')):
                    for function in (readonly_projections, scoped_projections):
                        x = guarded_copy(rng.normal(0, .1, (192, 17)).astype(dtype))
                        shapes = [(170, 129)] if function is readonly_projections else [(17, 129)]*2
                        weights = [guarded_copy(rng.normal(0, .1, s).astype(dtype)) for s in shapes]
                        out = guarded_empty((192, 129), 'f4')
                        with jit(function, compiler=compiler, pool=pool, backend=backend) as fn:
                            args = (x.array, *(w.array for w in weights), out.array)
                            ordinary = fn[3].compile(*args)
                            shared = compile_shared_grid(ordinary)
                            self.assertEqual(len(shared._shared.lowering.preparations), 2)
                            workspace = guarded_empty(shared.workspace_bytes, 'u1')
                            with ordinary.prepare(*args) as base, shared.prepare(*args, workspace=workspace.array) as call:
                                for replay in range(2):
                                    for w in weights:
                                        w.array[...] = rng.normal(0, .1, w.array.shape).astype(dtype)
                                    base()
                                    expected = out.array.copy()
                                    out.array.fill(np.nan)
                                    call()
                                    np.testing.assert_array_equal(expected.view('u4'), out.array.view('u4'))
                                    for guard in (x, *weights, out, workspace):
                                        guard.check()

    def test_c_and_llvm_recurrence(self):
        from aks import Schedule
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'loop-peeling')
        rng = np.random.default_rng(31103185)
        graph = recurrence()
        from unittest.mock import patch
        from aks import loop_peeling
        data = {n.attr('name'): rng.normal(0, .1, n.shape).astype('f4') for n in graph.inputs}
        for backend in ('c', 'llvm'):
            with patch.object(loop_peeling, 'peel', lambda g: g):
                baseline = compiler.build(graph, backend=backend, schedule=Schedule(matrix_engine='sme'))
            selected = compiler.build(graph, backend=backend, schedule=Schedule(matrix_engine='sme'))
            for repeat in range(2):
                data['state'][...] = rng.normal(0, .1, data['state'].shape)
                first, second = baseline(**data)[0], selected(**data)[0]
                np.testing.assert_array_equal(first.view('u4'), second.view('u4'))
                np.testing.assert_allclose(second, graph.interpret(**data)[0], rtol=2e-5, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
