"""Lazy invariant reuse in while conditions, with effects and replay intact."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, for_loop, input_tensor, while_loop
from aks.assertions import after, assertion
from aks.ir import as_tensor
from aks.control_flow import regions
from aks.loop_invariants import invariant_materializations
from aks.loop_state import state_plan
from aks.codegen import CEmitter, LLVMEmitter
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from test_atomic_memory import HAVE_LLVM, host_function
from test_control_flow import walk
from test_loop_invariants import program_for
from test_source_memory import invoke_program
from test_workspace_reuse import check_plan


def condition_graph(width=19, operation='sum', *, varying=False, fixed=False,
                    checked=False, body_invariant=False):
    x, values = input_tensor('x', (width,)), input_tensor('values', (width,))
    steps = input_tensor('steps', (), 'i32')
    def condition(i, state, capture, end):
        source = state if varying else capture
        if operation == 'cumsum': value = source.cumsum(0).max(0)
        else: value = source.sum(0)
        result = (i < end) & (value > 0)
        if checked:
            token = assertion(as_tensor(0, 'i32'), i < 2, 'condition checked', 'while-invariant')
            result = after(token, result)
        return result
    def update(i, state, capture, end):
        extra = capture.sum(0, keepdims=True) * .125 if body_invariant else 1
        return i + 1, state * .5 + extra
    if fixed:
        result = while_loop(condition, (as_tensor(0, 'i32'), x, values),
            lambda i, state, capture, end: (*update(i, state, capture, end), capture), captures=(steps,))
        result = result[:2]
    else:
        result = while_loop(condition, (as_tensor(0, 'i32'), x), update, captures=(values, steps))
    return Kernel('while_condition_' + operation, result)


def nested_graph(width=19):
    x = input_tensor('x', (width,))
    def outer(i, state):
        inner = while_loop(lambda j, value, capture: (j < 2) & (capture.cumsum(0).max(0) > 0),
            (as_tensor(0, 'i32'), state), lambda j, value, capture: (j + 1, value + 1), captures=(state,))[1]
        return -inner
    return Kernel('while_condition_nested_reset', for_loop(3, x, outer))


class WhileInvariantTests(unittest.TestCase):
    def test_only_stable_condition_materializations_are_guarded(self):
        for fixed in (False, True):
            for varying in (False, True):
                for operation in ('sum', 'cumsum'):
                    graph = condition_graph(operation=operation, varying=varying, fixed=fixed)
                    node = graph.outputs[0]
                    blocks = dict(regions(node))
                    leaders, moving = state_plan(blocks['body'], node.args[:node.attr('state_count')])
                    selected = invariant_materializations(blocks['condition'].nodes, leaders, moving,
                        [n for n in blocks['condition'].nodes if n.op in {'sum', 'max', 'cumsum'}])
                    self.assertEqual(bool(selected), not varying)
                    for engine in ('scalar', 'sve'):
                        for reuse in (False, True):
                            program = program_for(graph, engine, reuse)
                            with patch('aks.loop_invariants.invariant_materializations', return_value=frozenset()):
                                baseline = program_for(graph, engine, reuse)
                            emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                            changed = not varying and (engine == 'sve' or operation == 'cumsum')
                            for emitter in emitters:
                                self.assertEqual(emitter().emit(program) != emitter().emit(baseline), changed)
                            if changed:
                                loop = next(i for i in walk(program.body) if i.op == 'while')
                                self.assertTrue(any(i.op == 'if' for i in loop.body[:loop.attrs['condition_count']]))
                            if reuse: check_plan(self, program.workspace_plan)

    @unittest.skipUnless(HAVE_LLVM, 'host LLVM required')
    def test_host_zero_trips_changed_inputs_nested_reset_and_shared_first_flag(self):
        graphs = [condition_graph(8, operation='cumsum', fixed=fixed, body_invariant=body)
                  for fixed in (False, True) for body in (False, True)] + [nested_graph(8)]
        for graph in graphs:
            for reuse in (False, True):
                program = program_for(graph, 'scalar', reuse)
                with host_function(program, 'llvm') as function:
                    function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                    for count, sign in ((-2, 1), (0, 1), (1, 1), (4, 1), (3, -1), (2, 1)):
                        arrays = dict(x=np.arange(1, 9, dtype='f4') * sign,
                            values=np.arange(1, 9, dtype='f4') * sign, steps=np.array(count, 'i4'))
                        arrays = {n.attr('name'): arrays[n.attr('name')] for n in graph.inputs}
                        status, outputs = invoke_program(function, graph, arrays)
                        self.assertEqual(status, 0)
                        for actual, expected in zip(outputs, graph.interpret(**arrays)):
                            np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(HAVE_LLVM, 'host LLVM required')
    def test_condition_checks_run_on_every_test_including_final_false_test(self):
        from aks.assertions import assertion_status
        graph = condition_graph(8, operation='cumsum', checked=True)
        program = program_for(graph, 'scalar')
        with host_function(program, 'llvm') as function:
            function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
            for count in (0, 1, 2, 4, 0):
                arrays = dict(x=np.ones(8, 'f4'), values=np.ones(8, 'f4'), steps=np.array(count, 'i4'))
                status, _ = invoke_program(function, graph, arrays)
                expected = assertion_status('condition checked', 'while-invariant') if count >= 2 else 0
                self.assertEqual(status, expected)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeWhileInvariantTests(unittest.TestCase):
    def test_both_backends_engines_guards_aot_and_changed_input_replay(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiler = Compiler(cache_dir=root / 'cache')
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    for operation in ('sum', 'cumsum'):
                        for fixed in (False, True):
                            graph = condition_graph(operation=operation, fixed=fixed, body_invariant=True)
                            schedule = Schedule(matrix_engine=engine, state_rotation=True, workspace_reuse=True,
                                tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                            executable = compiler.build(graph, backend=backend, schedule=schedule)
                            path = root / f'{backend}-{engine}-{operation}-{fixed}'
                            export_bundle(executable, path)
                            executable = OperatorBundle(path).load()
                            arrays = dict(x=np.arange(1, 20, dtype='f4')[::-1],
                                values=np.ones(19, 'f4'), steps=np.array(0, 'i4'))
                            inputs = {name: guarded_copy(value) for name, value in arrays.items()}
                            arrays = {name: value.array for name, value in inputs.items()}
                            outputs = tuple(guarded_empty(n.shape, n.dtype.numpy_name) for n in graph.outputs)
                            scratch = guarded_empty((executable.workspace_bytes,), 'u1')
                            call = executable.prepare(**arrays, outputs=tuple(v.array for v in outputs), workspace=scratch.array)
                            for count, sign in ((-2, 1), (0, 1), (1, 1), (7, 1), (3, -1), (2, 1)):
                                arrays['steps'][...] = count
                                arrays['values'].fill(sign)
                                for actual, expected in zip(call(), graph.interpret(**arrays)):
                                    np.testing.assert_array_equal(actual, expected)
                                for value in (*inputs.values(), *outputs, scratch): value.check()

    def test_nested_resets_and_condition_failure_order(self):
        from aks.assertions import KernelAssertionError
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary))
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    schedule = Schedule(matrix_engine=engine, state_rotation=True, workspace_reuse=True,
                        tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                    graph = condition_graph(operation='cumsum', checked=True)
                    executable = compiler.build(graph, backend=backend, schedule=schedule)
                    for count in (0, 1, 2, 4, 0):
                        arrays = dict(x=np.ones(19, 'f4'), values=np.ones(19, 'f4'), steps=np.array(count, 'i4'))
                        if count >= 2:
                            with self.assertRaisesRegex(KernelAssertionError, 'condition checked'): executable(**arrays)
                        else:
                            for actual, expected in zip(executable(**arrays), graph.interpret(**arrays)):
                                np.testing.assert_array_equal(actual, expected)
                    graph = nested_graph()
                    executable = compiler.build(graph, backend=backend, schedule=schedule)
                    for sign in (1, -1, 1):
                        arrays = dict(x=np.ones(19, 'f4') * sign)
                        np.testing.assert_array_equal(executable(**arrays)[0], graph.interpret(**arrays)[0])


if __name__ == '__main__': unittest.main()
