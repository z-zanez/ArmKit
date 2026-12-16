import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, for_loop, input_tensor, while_loop
from aks.arm import lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.control_flow import loop_region
from aks.loop_state import state_plan
from aks.lowering import lower
from test_control_flow import walk
from test_atomic_memory import HAVE_LLVM, NATIVE, host_function
from test_source_memory import invoke_program


def duplicate_kernel(shape=(3, 19), *, counted=True):
    x, count = input_tensor('x', shape), input_tensor('count', (), 'i32')
    if counted:
        result = for_loop(count, (x, x, x),
                          lambda i, a, b, fixed: (a * .5 + fixed, b * .5 + fixed, fixed))
    else:
        result = while_loop(lambda i, a, b, fixed, end: i < end,
                            (count * 0, x, x, x),
                            lambda i, a, b, fixed, end: (i + 1, a * .5 + fixed, b * .5 + fixed, fixed),
                            captures=(count,))[1:]
    return Kernel('coalesced_counted' if counted else 'coalesced_while', result)


def unoptimized_plan(region, initial):
    indices = tuple(range(len(initial)))
    return indices, indices


def program_for(graph, engine, rotate, reuse=False):
    schedule = Schedule(matrix_engine=engine, state_rotation=rotate, workspace_reuse=reuse,
                        tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
    return lower(graph, schedule) if engine == 'scalar' else lower_sve(
        graph, schedule, Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))


class LoopStateTests(unittest.TestCase):
    def plan(self, initial, body):
        node = for_loop(3, initial, body)[0]
        return state_plan(loop_region(node), node.args[1:1 + node.attr('state_count')])

    def test_equivalent_recurrences_and_passthrough(self):
        x = input_tensor('x', (19,))
        self.assertEqual(self.plan((x, x), lambda i, a, b: (a + 1, b + 1)), ((0, 0), (0,)))
        self.assertEqual(self.plan((x, x), lambda i, a, b: (b, a)), ((0, 0), ()))
        self.assertEqual(self.plan((x, x), lambda i, a, b: (a, b)), ((0, 0), ()))
        self.assertEqual(self.plan((x, x), lambda i, a, b: (a + 1, b + 2)), ((0, 1), (0, 1)))

    def test_induction_refines_until_dependencies_split(self):
        x = input_tensor('x', (19,))
        # Initial equality alone is insufficient: the difference propagates
        # through multiple state dependencies on successive iterations.
        self.assertEqual(self.plan((x, x, x, x), lambda i, a, b, c, d: (b, c, d, d + 1)),
                         ((0, 1, 2, 3), (0, 1, 2, 3)))
        y = input_tensor('y', (19,))
        self.assertEqual(self.plan((x, y), lambda i, a, b: (a + 1, b + 1)), ((0, 1), (0, 1)))

    def test_signed_zero_and_non_reassociated_arithmetic(self):
        x = input_tensor('x', (19,))
        self.assertEqual(self.plan((x, x), lambda i, a, b: (a + 0.0, b + -0.0)), ((0, 1), (0, 1)))
        self.assertEqual(self.plan((x, x), lambda i, a, b: ((a + 1) + 2, b + (1 + 2))),
                         ((0, 1), (0, 1)))

    def test_nested_regions_remain_distinct(self):
        x = input_tensor('x', (19,))
        def body(i, a, b):
            return for_loop(2, a, lambda j, v: v + 1), for_loop(2, b, lambda j, v: v + 1)
        self.assertEqual(self.plan((x, x), body), ((0, 1), (0, 1)))

    def test_separate_effects_are_not_equivalent(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        x = input_tensor('x', (19,))
        def body(i, a, b):
            return tuple(after(assertion(as_tensor(0, 'i32'), i < 2, 'limit', 'loop'), value)
                         for value in (a, b))
        self.assertEqual(self.plan((x, x), body), ((0, 1), (0, 1)))

    def test_workspace_and_updates_reduced_on_both_engines(self):
        for counted in (False, True):
            graph = duplicate_kernel(counted=counted)
            for engine in ('scalar', 'sve'):
                for rotate in (False, True):
                    for reuse in (False, True):
                        with self.subTest(counted=counted, engine=engine, rotate=rotate, reuse=reuse):
                            result = program_for(graph, engine, rotate, reuse)
                            with patch('aks.loop_state.state_plan', unoptimized_plan):
                                baseline = program_for(graph, engine, rotate, reuse)
                            self.assertLess(result.workspace_bytes, baseline.workspace_bytes)
                            writes = lambda p: sum(i.op in {'workspace_store', 'arm_workspace_store',
                                'arm_workspace_store_i32'} for i in walk(p.body))
                            self.assertLess(writes(result), writes(baseline))
                            emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                            for emitter in emitters: emitter().emit(result)

    def test_reference_preserves_zero_trip_and_alias_independence(self):
        values = np.arange(57, dtype='f4').reshape(3, 19)[:, ::-1] / 8
        for counted in (False, True):
            graph = duplicate_kernel(counted=counted)
            for count in (-3, 0, 1, 2, 7):
                expected = values.copy()
                for _ in range(max(count, 0)): expected = expected * .5 + values
                result = graph.interpret(x=values, count=np.array(count, 'i4'))
                for actual, reference in zip(result, (expected, expected, values)):
                    np.testing.assert_array_equal(actual, reference)
                    self.assertFalse(np.shares_memory(actual, values))

    @unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM or allocated compiler required')
    def test_generated_execution_adversarial_and_effectful_states(self):
        from aks.assertions import after, assertion, assertion_status
        from aks.ir import as_tensor
        from aks.source_memory import buffer_input, memory_operation, memory_token
        x, count = input_tensor('x', (3, 19)), input_tensor('count', (), 'i32')
        ref = buffer_input('counter', (1,), 'i32')
        def body(i, a, b, fixed, counter):
            update = memory_operation(as_tensor(0, 'i32'), counter, 0, 1, operation='add', order='acq_rel')
            token = assertion(memory_token(update), i < 2, 'limit', 'loop-state')
            return a + 1, b + 1, after(token, fixed)
        effected = Kernel('effectful_state', for_loop(count, (x, x, x), body, captures=(ref,)))
        divergent = Kernel('refinement', for_loop(count, (x, x, x, x),
                            lambda i, a, b, c, d: (b, c, d, d + 1)))
        bits = np.array([0, 0x80000000, 0x7fc00123, 0x7f800000, 0xff800000, 0x3f800000], 'u4')
        values = np.resize(bits.view('f4'), (3, 19))[:, ::-1]
        for graph in (duplicate_kernel(), duplicate_kernel(counted=False), divergent, effected):
            for rotate in (False, True):
                program = program_for(graph, 'scalar', rotate, True)
                with host_function(program, 'llvm') as function:
                    function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                    for steps in (-3, 0, 1, 2, 4, 0):
                        arrays = dict(x=values, count=np.array(steps, 'i4'))
                        if graph is effected: arrays['counter'] = np.zeros(1, 'i4')
                        status, actual = invoke_program(function, program.kernel, arrays)
                        if graph is effected:
                            self.assertEqual(arrays['counter'][0], min(max(steps, 0), 3))
                            if steps > 2:
                                self.assertEqual(status, assertion_status('limit', 'loop-state'))
                                continue
                        self.assertEqual(status, 0)
                        reference = graph.interpret(**{name: value.copy() if name != 'counter' else np.zeros(1, 'i4')
                                                     for name, value in arrays.items()})
                        for left, right in zip(actual, reference):
                            np.testing.assert_array_equal(left.view('u4'), right.view('u4'))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeLoopStateTests(unittest.TestCase):
    def test_guards_replay_and_export_on_both_backends(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiler = Compiler(cache_dir=root / 'cache')
            for counted in (False, True):
                graph = duplicate_kernel(counted=counted)
                for backend in ('llvm', 'c'):
                    for engine in ('scalar', 'sve'):
                        for rotate in (False, True):
                            with self.subTest(counted=counted, backend=backend, engine=engine, rotate=rotate):
                                schedule = Schedule(matrix_engine=engine, state_rotation=rotate,
                                    workspace_reuse=True, tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                                executable = compiler.build(graph, backend=backend, schedule=schedule)
                                path = root / f'bundle-{counted}-{backend}-{engine}-{rotate}'
                                export_bundle(executable, path)
                                loaded = OperatorBundle(path).load()
                                original = (np.arange(57, dtype='f4') / 8).reshape(3, 19)[:, ::-1]
                                values = guarded_copy(original)
                                outputs = [guarded_empty(original.shape, 'f4') for _ in range(3)]
                                workspace = guarded_empty((loaded.workspace_bytes,), 'u1')
                                count = np.array(0, 'i4')
                                call = loaded.prepare(x=values.array, count=count,
                                    outputs=tuple(v.array for v in outputs), workspace=workspace.array)
                                for steps in (-3, 0, 1, 2, 7, 0):
                                    count[...] = steps
                                    expected = original.copy()
                                    for _ in range(max(steps, 0)): expected = expected * .5 + original
                                    actual = call()
                                    for value, reference in zip(actual, (expected, expected, original)):
                                        np.testing.assert_array_equal(value, reference)
                                    for value in outputs: value.check()
                                    workspace.check()
                                    values.check(unchanged=True)


if __name__ == '__main__': unittest.main()
