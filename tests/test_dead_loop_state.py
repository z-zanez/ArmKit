import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aks import Kernel, for_loop, input_tensor, while_loop
from aks.assertions import after, assertion, assertion_status
from aks.control_flow import loop_region
from aks.ir import as_tensor
from aks.loop_state import live_state_plan, state_plan
from aks.source_memory import buffer_input, memory_operation, memory_token
from test_atomic_memory import HAVE_LLVM, NATIVE, host_function
from test_control_flow import walk
from test_loop_state import program_for
from test_source_memory import invoke_program


def all_states(region, leaders, observed, condition=None):
    return frozenset(leaders), region.nodes


def dead_kernel(shape=(3, 19), *, counted=True, all_outputs=False):
    x, dead = input_tensor('x', shape), input_tensor('dead', shape)
    count, delta = input_tensor('count', (), 'i32'), input_tensor('delta', shape)
    def step(a, b, c):
        return a * .5 + 1, b.cumsum(len(shape) - 1) * .125 + c
    if counted:
        result = for_loop(count, (x, dead), lambda i, a, b, c: step(a, b, c), captures=(delta,))
    else:
        result = while_loop(lambda i, a, b, c, end: i < end, (count * 0, x, dead),
                            lambda i, a, b, c, end: (i + 1, *step(a, b, c)), captures=(delta, count))[1:]
    return Kernel('dead_state_for' if counted else 'dead_state_while', result if all_outputs else result[0])


def effect_kernel(*, fail=False):
    x, dead = input_tensor('x', (19,)), input_tensor('dead', (19,))
    count = input_tensor('count', (), 'i32')
    counter = buffer_input('counter', (1,), 'i32')
    def body(i, a, b, ref):
        update = memory_operation(as_tensor(0, 'i32'), ref, 0, 1, operation='add', order='acq_rel')
        token = memory_token(update)
        if fail: token = assertion(token, i < 2, 'retained-dead-check', 'dead-state')
        return a + 1, after(token, b * .5)
    result = for_loop(count, (x, dead), body, captures=(counter,))
    return Kernel('dead_state_effects', result[0])


def cases():
    x = (np.arange(57, dtype='f4') / 8).reshape(3, 19)[:, ::-1]
    for counted in (True, False):
        graph = dead_kernel(counted=counted)
        for steps in (-3, 0, 1, 2, 5):
            expected = x.copy()
            for _ in range(max(steps, 0)): expected = expected * .5 + 1
            yield graph, dict(x=x, dead=x * .1, delta=x * .01, count=np.array(steps, 'i4')), (expected,)
    a, b, c = (input_tensor(name, (19,)) for name in ('a', 'b', 'c'))
    count = input_tensor('count', (), 'i32')
    graph = Kernel('transitive_state', for_loop(count, (a, b, c), lambda i, s, t, u: (t, u, u + 1))[0])
    for steps in (0, 1, 2, 5):
        arrays = dict(a=np.arange(19, dtype='f4'), b=np.full(19, 2, 'f4'),
                      c=np.full(19, 3, 'f4'), count=np.array(steps, 'i4'))
        first, second, third = arrays['a'], arrays['b'], arrays['c']
        for _ in range(steps): first, second, third = second, third, third + 1
        yield graph, arrays, (first,)
    # The observed result can be a nonrepresentative coalesced state.
    alias = Kernel('observed_alias', for_loop(count, (a, b, a),
                   lambda i, s, dead, same: (s + 1, dead + 2, same + 1))[2])
    arrays = dict(a=np.arange(19, dtype='f4'), b=np.full(19, 2, 'f4'), count=np.array(3, 'i4'))
    yield alias, arrays, (arrays['a'] + 3,)


class DeadLoopStateTests(unittest.TestCase):
    def test_no_dead_initial_or_capture_copy_and_no_scan(self):
        for counted in (False, True):
            graph = dead_kernel(counted=counted)
            for engine in ('scalar', 'sve'):
                for rotate in (False, True):
                    with patch('aks.loop_state.live_state_plan', all_states):
                        baseline = program_for(graph, engine, rotate)
                    optimized = program_for(graph, engine, rotate)
                    self.assertLess(optimized.workspace_bytes, baseline.workspace_bytes)
                    self.assertLess(len(tuple(walk(optimized.body))), len(tuple(walk(baseline.body))))
                    signature = lambda program: tuple((n.op, n.type, n.attrs) for n in program.kernel.inputs)
                    self.assertEqual(signature(optimized), signature(baseline))
                    # Generated graphs preserve public argument names and order,
                    # including inputs only used by now-dead state.
                    self.assertEqual(tuple(n.attr('name') for n in optimized.kernel.inputs),
                                     tuple(n.attr('name') for n in graph.inputs))

    def test_transitive_dependencies_and_all_live_control(self):
        a, b, c = (input_tensor(name, (19,)) for name in ('a', 'b', 'c'))
        result = for_loop(3, (a, b, c), lambda i, s, t, u: (t, u, u + 1))
        region = loop_region(result[0])
        leaders, _ = state_plan(region, result[0].args[1:4])
        live, nodes = live_state_plan(region, leaders, (0,))
        self.assertEqual(live, {0, 1, 2})
        self.assertEqual(nodes, region.nodes)
        graph = dead_kernel(all_outputs=True)
        for engine in ('scalar', 'sve'):
            from aks.codegen import CEmitter, LLVMEmitter
            from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
            optimized = program_for(graph, engine, True)
            with patch('aks.loop_state.live_state_plan', all_states):
                baseline = program_for(graph, engine, True)
            emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
            for emitter in emitters: self.assertEqual(emitter().emit(optimized), emitter().emit(baseline))

    def test_nested_regions_remain_live_even_if_result_is_unused(self):
        x = input_tensor('x', (19,))
        dead = input_tensor('dead', (19,))
        result = for_loop(3, (x, dead), lambda i, a, b:
                          (a + 1, while_loop(lambda s: s.sum() < 3, b, lambda s: s + 1)))
        region = loop_region(result[0])
        live, nodes = live_state_plan(region, (0, 1), (0,))
        self.assertEqual(live, {0, 1})
        self.assertTrue(any(n.op == 'while_result' for n in nodes))

    @unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM or allocated compiler required')
    def test_generated_values_and_public_signature(self):
        for graph, arrays, expected in cases():
            for rotate in (False, True):
                program = program_for(graph, 'scalar', rotate, True)
                with host_function(program, 'llvm') as function:
                    function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                    status, result = invoke_program(function, program.kernel, arrays)
                self.assertEqual(status, 0)
                for left, right in zip(result, expected): np.testing.assert_array_equal(left, right)

    @unittest.skipUnless(HAVE_LLVM or NATIVE, 'host LLVM or allocated compiler required')
    def test_dead_outputs_do_not_erase_mutations_or_lazy_failures(self):
        for fail in (False, True):
            graph = effect_kernel(fail=fail)
            for rotate in (False, True):
                program = program_for(graph, 'scalar', rotate, True)
                with host_function(program, 'llvm') as function:
                    function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                    for steps in (-2, 0, 1, 4, 1):
                        arrays = dict(x=np.ones(19, 'f4'), dead=np.arange(19, dtype='f4'),
                                      counter=np.zeros(1, 'i4'), count=np.array(steps, 'i4'))
                        status, result = invoke_program(function, program.kernel, arrays)
                        self.assertEqual(arrays['counter'][0], min(max(steps, 0), 3) if fail else max(steps, 0))
                        if fail and steps > 2:
                            self.assertEqual(status, assertion_status('retained-dead-check', 'dead-state'))
                        else:
                            self.assertEqual(status, 0)
                            np.testing.assert_array_equal(result[0], arrays['x'] + max(steps, 0))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeDeadLoopStateTests(unittest.TestCase):
    def test_unobserved_effects_and_failures_on_both_engines(self):
        from aks import Schedule
        from aks.assertions import KernelAssertionError
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary))
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    for fail in (False, True):
                        graph = effect_kernel(fail=fail)
                        schedule = Schedule(matrix_engine=engine, state_rotation=True, workspace_reuse=True,
                            tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                        executable = compiler.build(graph, backend=backend, schedule=schedule)
                        for steps in (-2, 0, 1, 4, 1):
                            counter = np.zeros(1, 'i4')
                            arrays = dict(x=np.ones(19, 'f4'), dead=np.arange(19, dtype='f4'),
                                          counter=counter, count=np.array(steps, 'i4'))
                            if fail and steps > 2:
                                with self.assertRaisesRegex(KernelAssertionError, 'retained-dead-check'):
                                    executable(**arrays)
                            else:
                                result = executable(**arrays)
                                np.testing.assert_array_equal(result[0], arrays['x'] + max(steps, 0))
                            self.assertEqual(counter[0], min(max(steps, 0), 3) if fail else max(steps, 0))

    def test_both_backends_guards_replay_and_export(self):
        from aks import OperatorBundle, Schedule, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiler, compiled = Compiler(cache_dir=root / 'cache'), {}
            for graph, arrays, expected in cases():
                for backend in ('llvm', 'c'):
                    for engine in ('scalar', 'sve'):
                        for rotate in (False, True):
                            key = (graph.digest, backend, engine, rotate)
                            if key not in compiled:
                                schedule = Schedule(matrix_engine=engine, state_rotation=rotate,
                                    workspace_reuse=True, tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                                built = compiler.build(graph, backend=backend, schedule=schedule)
                                path = root / f'bundle-{len(compiled)}'
                                export_bundle(built, path)
                                compiled[key] = OperatorBundle(path).load()
                            executable = compiled[key]
                            inputs = {name: guarded_copy(array) for name, array in arrays.items()}
                            outputs = [guarded_empty(value.shape, value.dtype) for value in expected]
                            scratch = guarded_empty((executable.workspace_bytes,), 'u1')
                            call = executable.prepare(**{name: value.array for name, value in inputs.items()},
                                outputs=tuple(value.array for value in outputs), workspace=scratch.array)
                            for _ in range(2):
                                for actual, reference in zip(call(), expected):
                                    np.testing.assert_array_equal(actual, reference)
                                for value in outputs: value.check()
                                for value in inputs.values(): value.check(unchanged=True)
                                scratch.check()


if __name__ == '__main__': unittest.main()
