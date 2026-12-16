"""Private loop snapshots: coordinate proofs, lifetime safety and real host IR."""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aks import Kernel, for_loop, input_tensor, select, while_loop
from aks.control_flow import loop_region
from aks.loop_state import inplace_state_plan, live_state_plan, state_plan
from aks.lowering import Lowerer
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from test_atomic_memory import HAVE_LLVM, NATIVE, host_function
from test_control_flow import walk
from test_loop_state import program_for
from test_source_memory import invoke_program
from test_workspace_reuse import check_plan


def planned(initial, body, observed=None):
    result = for_loop(3, initial, body)
    node = result[0] if isinstance(result, tuple) else result
    region = loop_region(node)
    count = node.attr('state_count')
    leaders, moving = state_plan(region, node.args[1:count + 1])
    live, _ = live_state_plan(region, leaders, range(count) if observed is None else observed)
    return inplace_state_plan(region, leaders, live, tuple(i for i in moving if i in live))


def independent_kernel(*, counted=True, dtype='f32', mixed=False):
    x = input_tensor('x', (3, 19), dtype)
    y = input_tensor('y', (3, 19), dtype)
    count = input_tensor('count', (), 'i32')
    update = lambda a: select(a > 0, a + 2, a - 1)
    if mixed:
        # The first update may overwrite x; y is still read by another state.
        advance = lambda a, b, c: (update(a), b + 1, c + b)
    else:
        advance = lambda a, b, c: (update(a), b + 1, c)
    if counted:
        result = for_loop(count, (x, y, y + 2), lambda i, a, b, c: advance(a, b, c))
    else:
        result = while_loop(lambda i, a, b, c, end: i < end,
                            (count * 0, x, y, y + 2),
                            lambda i, a, b, c, end: (i + 1, *advance(a, b, c)),
                            captures=(count,))[1:]
    return Kernel('inplace_' + ('for' if counted else 'while') + '_' + dtype, result)


class InplaceLoopStateTests(unittest.TestCase):
    def test_coordinate_preserving_pointwise_and_coalesced_states(self):
        x = input_tensor('x', (3, 19))
        self.assertEqual(planned(x, lambda i, a: select(a > 0, a + 1, a * 2)), {0})
        self.assertEqual(planned((x, x), lambda i, a, b: (a + b, b + a)), {0})
        self.assertEqual(planned((x, x), lambda i, a, b: (a + 1, b)), {0})
        self.assertEqual(planned(x, lambda i, a: a * 0 + i.cast('f32')), {0})

    def test_other_updates_keep_old_snapshot_including_aliases(self):
        x = input_tensor('x', (3, 19))
        self.assertEqual(planned((x, x + 1), lambda i, a, b: (a + 1, b + a)), {1})
        self.assertEqual(planned((x, x + 1), lambda i, a, b: (a + b, b + a)), set())
        self.assertEqual(planned((x, x, x + 1),
                                lambda i, a, b, c: (a + 1, b + 1, c + b)), {2})
        self.assertEqual(planned((x, x + 1), lambda i, a, b: (a + 1, b + a), observed=(0,)), {0})

    def test_cross_coordinate_and_nested_paths_remain_out_of_place(self):
        x = input_tensor('x', (3, 3))
        bodies = (
            lambda i, a: a.T + 1,
            lambda i, a: a.sum().broadcast_to(a.shape) + a,
            lambda i, a: a.reshape((9,)).reshape((3, 3)) + 1,
            lambda i, a: for_loop(2, a, lambda j, b: b + 1),
        )
        for body in bodies:
            self.assertFalse(planned(x, body))
        index = input_tensor('index', (19,), 'i32')
        vector = input_tensor('vector', (19,))
        self.assertFalse(planned((vector, index), lambda i, a, ix: (a.gather(ix, other=0), ix)))

    def test_scalar_empty_and_widened_storage_keep_old_path(self):
        for shape in ((), (1,), (0,), (3, 19)):
            for dtype in ('f32', 'f64', 'i32', 'f16', 'bf16', 'i8', 'u8'):
                x = input_tensor('x', shape, dtype)
                expected = {0} if shape == (3, 19) and dtype in ('f32', 'f64', 'i32') else set()
                self.assertEqual(planned(x, lambda i, a: a + 1), expected)

    def test_workspace_copy_counts_and_both_emission_paths(self):
        for counted in (False, True):
            for engine in ('scalar', 'sve'):
                for rotate in (False, True):
                    for reuse in (False, True):
                        with self.subTest(counted=counted, engine=engine, rotate=rotate, reuse=reuse):
                            graph = independent_kernel(counted=counted)
                            candidate = program_for(graph, engine, rotate, reuse)
                            with patch('aks.loop_state.inplace_state_plan', return_value=frozenset()):
                                baseline = program_for(graph, engine, rotate, reuse)
                            self.assertLess(candidate.workspace_bytes, baseline.workspace_bytes)
                            writes = lambda p: sum(i.op in {'workspace_store', 'arm_workspace_store',
                                'arm_workspace_store_i32'} for i in walk(p.body))
                            if not rotate: self.assertLess(writes(candidate), writes(baseline))
                            if reuse: check_plan(self, candidate.workspace_plan)
                            emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                            for emitter in emitters: emitter().emit(candidate)

    def test_update_marker_preserves_incoming_contents_before_allocation(self):
        original = Lowerer.update_materialized
        checked = []
        def inspect(lowerer, source, destination, *, inplace=False):
            body = original(lowerer, source, destination, inplace=inplace)
            if inplace:
                self.assertEqual(body[0].op, 'workspace_touch')
                self.assertEqual(body[0].attrs['buffers'], (lowerer.materialized[destination][0],))
                self.assertNotIn(lowerer.materialized[destination][0], lowerer.workspace_rotations)
                checked.append(destination)
            return body
        with patch.object(Lowerer, 'update_materialized', inspect), \
                patch('aks.loop_state.fused_state_plan', return_value=()):
            for counted in (False, True):
                for engine in ('scalar', 'sve'):
                    program_for(independent_kernel(counted=counted, mixed=True), engine, True, True)
        self.assertEqual(len(checked), 8)

    @unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM or allocated compiler required')
    def test_generated_replay_with_mixed_states_tails_and_input_snapshots(self):
        for dtype, numpy_dtype in (('f32', 'f4'), ('f64', 'f8'), ('i32', 'i4')):
            for counted in (False, True):
                for mixed in (False, True):
                    graph = independent_kernel(counted=counted, dtype=dtype, mixed=mixed)
                    for rotate in (False, True):
                        program = program_for(graph, 'scalar', rotate, True)
                        with host_function(program, 'llvm') as function:
                            function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                            for steps in (-3, 0, 1, 2, 5, 0):
                                x = (np.arange(57).reshape(3, 19) - 28).astype(numpy_dtype)[:, ::-1]
                                y = (np.arange(57).reshape(3, 19) % 7).astype(numpy_dtype)
                                before_x, before_y = x.copy(), y.copy()
                                arrays = dict(x=x, y=y, count=np.array(steps, 'i4'))
                                a, b, c = x.copy(), y.copy(), y + 2
                                for _ in range(max(steps, 0)):
                                    a, b, c = np.where(a > 0, a + 2, a - 1), b + 1, c + b if mixed else c
                                status, actual = invoke_program(function, graph, arrays)
                                self.assertEqual(status, 0)
                                for value, expected in zip(actual, (a, b, c)):
                                    np.testing.assert_array_equal(value, expected)
                                np.testing.assert_array_equal(x, before_x)
                                np.testing.assert_array_equal(y, before_y)

    @unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM or allocated compiler required')
    def test_while_condition_reads_current_inplace_snapshot(self):
        x = input_tensor('x', (19,))
        graph = Kernel('inplace_condition', while_loop(lambda a: a.max() < 8, x, lambda a: a + 1))
        for rotate in (False, True):
            program = program_for(graph, 'scalar', rotate, True)
            with host_function(program, 'llvm') as function:
                function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                for start in (0, 8, 5, 10):
                    values = (np.arange(19) % 3).astype('f4') + start
                    expected = values.copy()
                    while expected.max() < 8: expected += 1
                    status, actual = invoke_program(function, graph, dict(x=values))
                    self.assertEqual(status, 0)
                    np.testing.assert_array_equal(actual[0], expected)

    @unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM or allocated compiler required')
    def test_reordering_fallback_nested_captures_and_integer_overflow(self):
        x = input_tensor('x', (3, 3))
        count = input_tensor('count', (), 'i32')
        transposed = Kernel('transpose_fallback', for_loop(count, x, lambda i, a: a.T + 1))
        def outer(i, a):
            return for_loop(2, a, lambda j, b, fixed: b + fixed, captures=(a,))
        nested = Kernel('nested_inplace', for_loop(count, x, outer))
        integer = input_tensor('x', (3, 3), 'i32')
        overflow = Kernel('overflow_inplace', for_loop(count, integer, lambda i, a: a + 1))
        for graph in (transposed, nested, overflow):
            for rotate in (False, True):
                program = program_for(graph, 'scalar', rotate, True)
                with host_function(program, 'llvm') as function:
                    function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                    for steps in (0, 1, 2, 5):
                        values = np.arange(9, dtype='f4').reshape(3, 3)[:, ::-1]
                        if graph is overflow:
                            values = np.arange(2147483643, 2147483652, dtype='i8').astype('i4').reshape(3, 3)
                        expected = values.copy()
                        for _ in range(steps):
                            if graph is transposed: expected = expected.T + 1
                            elif graph is nested: expected = expected + expected + expected
                            else: expected = (expected.astype('i8') + 1).astype('i4')
                        status, actual = invoke_program(function, graph, dict(x=values, count=np.array(steps, 'i4')))
                        self.assertEqual(status, 0)
                        np.testing.assert_array_equal(actual[0], expected)


@unittest.skipUnless(NATIVE, 'scheduled native job required')
class NativeInplaceLoopStateTests(unittest.TestCase):
    def test_sve_scalar_replay_guards_and_deployment(self):
        from aks import OperatorBundle, Schedule, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiler = Compiler(cache_dir=root / 'cache')
            for counted in (False, True):
                for backend in ('llvm', 'c'):
                    for engine in ('scalar', 'sve'):
                        for rotate in (False, True):
                            graph = independent_kernel(counted=counted, mixed=True)
                            schedule = Schedule(matrix_engine=engine, state_rotation=rotate, workspace_reuse=True,
                                tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                            executable = compiler.build(graph, backend=backend, schedule=schedule)
                            bundle = root / f'bundle-{counted}-{backend}-{engine}-{rotate}'
                            export_bundle(executable, bundle)
                            loaded = OperatorBundle(bundle).load()
                            x = guarded_copy((np.arange(57, dtype='f4') - 28).reshape(3, 19)[:, ::-1])
                            y = guarded_copy((np.arange(57, dtype='f4') % 7).reshape(3, 19))
                            outputs = tuple(guarded_empty((3, 19), 'f4') for _ in range(3))
                            scratch = guarded_empty((loaded.workspace_bytes,), 'u1')
                            count = np.array(0, 'i4')
                            call = loaded.prepare(x=x.array, y=y.array, count=count,
                                outputs=tuple(v.array for v in outputs), workspace=scratch.array)
                            for steps in (-3, 0, 1, 2, 5, 0):
                                count[...] = steps
                                a, b, c = x.array.copy(), y.array.copy(), y.array + 2
                                for _ in range(max(steps, 0)):
                                    a, b, c = np.where(a > 0, a + 2, a - 1), b + 1, c + b
                                for actual, expected in zip(call(), (a, b, c)):
                                    np.testing.assert_array_equal(actual, expected)
                                for value in outputs: value.check()
                                scratch.check()
                                x.check(unchanged=True)
                                y.check(unchanged=True)


if __name__ == '__main__': unittest.main()
