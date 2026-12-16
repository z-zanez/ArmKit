"""Simultaneous coordinate-local state updates without next-state arrays."""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aks import Kernel, for_loop, input_tensor, while_loop
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.control_flow import loop_region
from aks.loop_state import fused_state_plan, live_state_plan, state_plan
from aks.lowering import Lowerer
from aks.sve_reduction import SVEReductionLowerer
from test_atomic_memory import HAVE_LLVM, NATIVE, host_function
from test_control_flow import walk
from test_loop_state import program_for
from test_source_memory import invoke_program
from test_workspace_reuse import check_plan


def planned(initial, body, observed=None):
    node = for_loop(3, initial, body)[0]
    region = loop_region(node)
    count = node.attr('state_count')
    leaders, moving = state_plan(region, node.args[1:count + 1])
    live, _ = live_state_plan(region, leaders, range(count) if observed is None else observed)
    return fused_state_plan(region, leaders, live, tuple(i for i in moving if i in live))


def coupled_kernel(shape=(3, 19), *, counted=True, dtype='f32', swap=False):
    x, y = input_tensor('x', shape, dtype), input_tensor('y', shape, dtype)
    count = input_tensor('count', (), 'i32')
    advance = (lambda a, b: (b, a)) if swap else (lambda a, b: (b + 1, a + b))
    if counted:
        result = for_loop(count, (x, y), lambda i, a, b: advance(a, b))
    else:
        result = while_loop(lambda i, a, b, end: i < end, (count * 0, x, y),
                            lambda i, a, b, end: (i + 1, *advance(a, b)), captures=(count,))[1:]
    return Kernel('fused_state_' + ('for' if counted else 'while') + '_' + dtype, result)


class FusedLoopStateTests(unittest.TestCase):
    def test_closed_chains_cycles_coalesced_aliases_and_separate_components(self):
        x = input_tensor('x', (3, 19))
        self.assertEqual(planned((x, x + 1), lambda i, a, b: (b + 1, a + b)), ((0, 1),))
        self.assertEqual(planned((x, x + 1), lambda i, a, b: (a + 1, b + a)), ((0, 1),))
        self.assertEqual(planned((x, x, x + 1), lambda i, a, b, c: (c, c, a + b)), ((0, 2),))
        self.assertEqual(planned(tuple(x + j for j in range(4)),
                                lambda i, a, b, c, d: (b, a, d + 1, c)), ((0, 1), (2, 3)))

    def test_outside_readers_shapes_storage_and_group_budget(self):
        x = input_tensor('x', (3, 19))
        scalar = input_tensor('scalar', ())
        self.assertFalse(planned((x, x + 1, scalar), lambda i, a, b, s: (b, a + 1, a.sum().sum())))
        self.assertEqual(planned((x, x + 1, scalar), lambda i, a, b, s: (b + s, a + 1, s + 1)), ((0, 1),))
        self.assertEqual(planned((x, x + 1, scalar), lambda i, a, b, s: (b, a + 1, a.sum().sum()), observed=(0,)), ((0, 1),))
        self.assertFalse(planned((x, scalar), lambda i, a, s: (a + s, a.sum().sum())))
        integer = input_tensor('integer', (3, 19), 'i32')
        self.assertFalse(planned((x, integer), lambda i, a, b:
                                (a + b.cast('f32'), a.cast('i32', rounding='trunc', saturate=True))))
        for dtype in ('f16', 'bf16', 'i8', 'u8'):
            a = input_tensor('a', (19,), dtype)
            self.assertFalse(planned((a, a + 1), lambda i, a, b: (b, a)))
        self.assertEqual(planned(tuple(x + j for j in range(4)),
                                lambda i, a, b, c, d: (b, c, d, a)), ((0, 1, 2, 3),))
        self.assertFalse(planned(tuple(x + j for j in range(5)), lambda i, *states: (*states[1:], states[0])))

    def test_coordinate_changes_and_effects_retain_out_of_place_path(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        x = input_tensor('x', (3, 3))
        for body in (lambda i, a, b: (b.T, a + 1),
                     lambda i, a, b: (b + a.sum(), a + 1),
                     lambda i, a, b: (for_loop(2, b, lambda j, v: v + 1), a),
                     lambda i, a, b: (after(assertion(as_tensor(0, 'i32'), i < 2, 'limit', 'fusion'), b), a)):
            self.assertFalse(planned((x, x + 1), body))

    def test_capacity_both_engines_and_shared_expression_loads_before_stores(self):
        stores = {'workspace_store', 'arm_workspace_store', 'arm_workspace_store_i32'}
        loads = {'workspace_load', 'arm_workspace_load', 'arm_workspace_load_i32'}
        checked = []
        def inspect(original):
            def wrapper(lowerer, sources, destinations):
                body = original(lowerer, sources, destinations)
                self.assertEqual(body[0].op, 'workspace_touch')
                self.assertEqual(len(set(body[0].attrs['buffers'])), 2)
                self.assertFalse(set(body[0].attrs['buffers']) & lowerer.workspace_rotations.keys())
                operations = [i.op for i in walk(body)]
                first_store = next(i for i, op in enumerate(operations) if op in stores)
                self.assertTrue(all(op not in loads for op in operations[first_store:]))
                self.assertEqual(sum(op in loads for op in operations), 2)
                checked.append(body)
                return body
            return wrapper
        for engine, lowerer in (('scalar', Lowerer), ('sve', SVEReductionLowerer)):
            for counted in (False, True):
                for rotate in (False, True):
                    graph = coupled_kernel(counted=counted)
                    with patch.object(lowerer, 'update_materialized_group', inspect(lowerer.update_materialized_group)):
                        candidate = program_for(graph, engine, rotate, True)
                    with patch('aks.loop_state.fused_state_plan', return_value=()):
                        baseline = program_for(graph, engine, rotate, True)
                    self.assertLess(candidate.workspace_bytes, baseline.workspace_bytes)
                    check_plan(self, candidate.workspace_plan)
                    emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                    for emitter in emitters: emitter().emit(candidate)
        self.assertEqual(len(checked), 8)

    @unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM or allocated compiler required')
    def test_generated_values_overflow_replay_and_input_immutability(self):
        for dtype, storage in (('f32', 'f4'), ('f64', 'f8'), ('i32', 'i4')):
            for counted in (False, True):
                for rotate in (False, True):
                    graph = coupled_kernel(counted=counted, dtype=dtype)
                    program = program_for(graph, 'scalar', rotate, True)
                    with host_function(program, 'llvm') as function:
                        function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                        for steps in (-3, 0, 1, 2, 5, 0):
                            values = np.arange(57).reshape(3, 19) - 28
                            if dtype == 'i32': values = values + 2147483635
                            x, y = values.astype(storage)[:, ::-1], (values + 7).astype(storage)
                            a, b = x.copy(), y.copy()
                            for _ in range(max(steps, 0)):
                                if dtype == 'i32':
                                    a, b = ((b.astype('i8') + 1).astype(storage),
                                            (a.astype('i8') + b.astype('i8')).astype(storage))
                                else: a, b = b + 1, a + b
                            status, actual = invoke_program(function, graph, dict(x=x, y=y, count=np.array(steps, 'i4')))
                            self.assertEqual(status, 0)
                            for result, expected in zip(actual, (a, b)):
                                np.testing.assert_array_equal(result, expected)
                            np.testing.assert_array_equal(x, values.astype(storage)[:, ::-1])
                            np.testing.assert_array_equal(y, (values + 7).astype(storage))

    @unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM or allocated compiler required')
    def test_swap_preserves_nan_payload_signed_zero_and_mutable_replay(self):
        bits = np.array([0, 0x80000000, 0x7fc00123, 0x7f800000, 0xff800000, 0x3f800000], 'u4')
        for counted in (False, True):
            graph = coupled_kernel(counted=counted, swap=True)
            program = program_for(graph, 'scalar', True, True)
            with host_function(program, 'llvm') as function:
                function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                for steps in (0, 1, 2, 7, 0):
                    x = np.resize(bits, (3, 19)).view('f4')[:, ::-1]
                    y = np.resize(np.roll(bits, steps), (3, 19)).view('f4')
                    status, actual = invoke_program(function, graph, dict(x=x, y=y, count=np.array(steps, 'i4')))
                    self.assertEqual(status, 0)
                    for result, expected in zip(actual, (y, x) if steps % 2 else (x, y)):
                        np.testing.assert_array_equal(result.view('u4'), expected.view('u4'))

    @unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM or allocated compiler required')
    def test_random_two_to_four_state_recurrences_and_singleton_axes(self):
        rng = np.random.default_rng(271828)
        for case in range(18):
            n = 2 + case % 3
            shape = ((3, 19), (19, 1), (1, 3, 5))[case % 3]
            inputs = tuple(input_tensor('x' + str(i), shape) for i in range(n))
            weights = rng.choice([-1.0, -.5, .5, 1.0], size=n).tolist()
            count = input_tensor('count', (), 'i32')
            def advance(*states):
                return tuple(states[i] * weights[i] + states[(i + 1) % n] for i in range(n))
            if case % 2:
                result = for_loop(count, inputs, lambda i, *states: advance(*states))
            else:
                result = while_loop(lambda i, *states: i < states[-1], (count * 0, *inputs),
                                    lambda i, *states: (i + 1, *advance(*states[:-1])), captures=(count,))[1:]
            graph = Kernel('random_fused_' + str(case), result)
            for engine in ('scalar', 'sve'):
                program = program_for(graph, engine, bool(case % 2), True)
                emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                for emitter in emitters: emitter().emit(program)
            program = program_for(graph, 'scalar', bool(case % 2), True)
            with host_function(program, 'llvm') as function:
                function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                for steps in (0, 1, 4):
                    arrays = {node.attr('name'): rng.integers(-8, 9, size=shape).astype('f4') / 8 for node in inputs}
                    expected = tuple(arrays[node.attr('name')].copy() for node in inputs)
                    for _ in range(steps):
                        expected = tuple(expected[i] * weights[i] + expected[(i + 1) % n] for i in range(n))
                    status, actual = invoke_program(function, graph, dict(arrays, count=np.array(steps, 'i4')))
                    self.assertEqual(status, 0)
                    for value, reference in zip(actual, expected): np.testing.assert_array_equal(value, reference)


@unittest.skipUnless(NATIVE, 'scheduled native job required')
class NativeFusedLoopStateTests(unittest.TestCase):
    def test_two_backends_typed_sve_replay_guards_and_deployment(self):
        from aks import OperatorBundle, Schedule, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiler = Compiler(cache_dir=root / 'cache')
            for dtype, storage in (('f32', 'f4'), ('i32', 'i4')):
                for counted in (False, True):
                    for backend in ('llvm', 'c'):
                        for engine in ('scalar', 'sve'):
                            graph = coupled_kernel(counted=counted, dtype=dtype)
                            schedule = Schedule(matrix_engine=engine, state_rotation=True, workspace_reuse=True,
                                tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                            executable = compiler.build(graph, backend=backend, schedule=schedule)
                            bundle = root / f'bundle-{dtype}-{counted}-{backend}-{engine}'
                            export_bundle(executable, bundle)
                            loaded = OperatorBundle(bundle).load()
                            x = guarded_copy((np.arange(57) - 28).astype(storage).reshape(3, 19)[:, ::-1])
                            y = guarded_copy((np.arange(57) % 7).astype(storage).reshape(3, 19))
                            outputs = tuple(guarded_empty((3, 19), storage) for _ in range(2))
                            scratch = guarded_empty((loaded.workspace_bytes,), 'u1')
                            count = np.array(0, 'i4')
                            call = loaded.prepare(x=x.array, y=y.array, count=count,
                                outputs=tuple(v.array for v in outputs), workspace=scratch.array)
                            for steps in (-3, 0, 1, 2, 5, 0):
                                count[...] = steps
                                a, b = x.array.copy(), y.array.copy()
                                for _ in range(max(steps, 0)): a, b = b + 1, a + b
                                for actual, expected in zip(call(), (a, b)):
                                    np.testing.assert_array_equal(actual, expected)
                                for value in outputs: value.check()
                                scratch.check()
                                x.check(unchanged=True)
                                y.check(unchanged=True)


if __name__ == '__main__': unittest.main()
