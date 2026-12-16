import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, for_loop, input_tensor, while_loop
from aks.arm import lower_sve
from aks.codegen import CEmitter, LLVMEmitter
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.control_flow import loop_region, regions
from aks.loop_invariants import invariant_materializations
from aks.loop_state import state_plan
from aks.lowering import lower
from test_control_flow import walk
from test_workspace_reuse import check_plan
from test_atomic_memory import HAVE_LLVM, host_function
from test_source_memory import invoke_program


def graph_for(width=19, counted=True, operation='sum', varying=False, fixed_state=False):
    x, capture = input_tensor('x', (width,)), input_tensor('capture', (width,))
    steps = input_tensor('steps', (), 'i32')
    def update(state, value):
        value = state if varying else value
        if operation == 'cumsum': extra = value.cumsum(0)
        elif operation == 'max': extra = value.max(0, keepdims=True)
        else: extra = value.sum(0, keepdims=True)
        return state * .5 + extra * .125
    if counted:
        if fixed_state:
            result = for_loop(steps, (x, capture), lambda i, state, fixed: (update(state, fixed), fixed))[0]
        else:
            result = for_loop(steps, x, lambda i, state, value: update(state, value), captures=(capture,))
    else:
        if fixed_state:
            result = while_loop(lambda i, state, fixed, end: i < end, (steps * 0, x, capture),
                lambda i, state, fixed, end: (i + 1, update(state, fixed), fixed), captures=(steps,))[1]
        else:
            result = while_loop(lambda i, state, value, end: i < end, (steps * 0, x),
                lambda i, state, value, end: (i + 1, update(state, value)), captures=(capture, steps))[1]
    return Kernel('invariant_' + operation + ('_for' if counted else '_while'), result)


def program_for(graph, engine, reuse=True):
    schedule = Schedule(matrix_engine=engine, workspace_reuse=reuse, state_rotation=True,
                        tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
    if engine == 'scalar': return lower(graph, schedule)
    return lower_sve(graph, schedule, Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))


def no_invariants(*args): return frozenset()


class LoopInvariantTests(unittest.TestCase):
    def test_capture_and_passthrough_selection_excludes_changing_state(self):
        for counted in (False, True):
            for fixed in (False, True):
                for varying in (False, True):
                    graph = graph_for(counted=counted, fixed_state=fixed, varying=varying)
                    node = graph.outputs[0]
                    region = loop_region(node) if counted else dict(regions(node))['body']
                    count = node.attr('state_count')
                    initial = node.args[1:count + 1] if counted else node.args[:count]
                    leaders, moving = state_plan(region, initial)
                    candidates = frozenset(n for n in region.nodes if n.op == 'sum')
                    selected = invariant_materializations(region.nodes, leaders, moving, candidates)
                    self.assertEqual(bool(selected), not varying)

    def test_lazy_materialization_codegen_workspace_and_unchanged_controls(self):
        for counted in (False, True):
            for engine in ('scalar', 'sve'):
                emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                for operation in ('sum', 'max', 'cumsum'):
                    graph = graph_for(counted=counted, operation=operation)
                    for reuse in (False, True):
                        program = program_for(graph, engine, reuse)
                        with patch('aks.loop_invariants.invariant_materializations', no_invariants):
                            baseline = program_for(graph, engine, reuse)
                        self.assertGreater(sum(i.op == 'if' for i in walk(program.body)),
                                           sum(i.op == 'if' for i in walk(baseline.body)))
                        if reuse: check_plan(self, program.workspace_plan)
                        for emitter in emitters: emitter().emit(program)
                    control = graph_for(counted=counted, operation=operation, varying=True)
                    optimized = program_for(control, engine)
                    with patch('aks.loop_invariants.invariant_materializations', no_invariants):
                        baseline = program_for(control, engine)
                    for emitter in emitters:
                        self.assertEqual(emitter().emit(optimized), emitter().emit(baseline))

    def test_checks_and_indexing_are_not_invariant_dependencies(self):
        from aks.assertions import assertion, after
        from aks.ir import as_tensor
        x, capture = input_tensor('x', (19,)), input_tensor('capture', (19,))
        steps = input_tensor('steps', (), 'i32')
        def body(i, state, values):
            token = assertion(as_tensor(0, 'i32'), i < 2, 'iteration check', 'invariant-test')
            return state + after(token, values).sum(0, keepdims=True)
        graph = Kernel('invariant_check', for_loop(steps, x, body, captures=(capture,)))
        region = loop_region(graph.outputs[0])
        leaders, moving = state_plan(region, (x,))
        self.assertFalse(invariant_materializations(region.nodes, leaders, moving, region.nodes))

    @unittest.skipUnless(HAVE_LLVM, 'host LLVM required')
    def test_host_values_zero_trips_replay_and_nested_initialization(self):
        for counted in (False, True):
            for operation in ('sum', 'cumsum'):
                for fixed in (False, True):
                    graph = graph_for(8, counted, operation, fixed_state=fixed)
                    program = program_for(graph, 'scalar')
                    with host_function(program, 'llvm') as function:
                        function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                        for steps in (-2, 0, 1, 4, 2):
                            arrays = dict(x=np.arange(8, dtype='f4'), capture=np.arange(8, dtype='f4') * steps,
                                          steps=np.array(steps, 'i4'))
                            status, outputs = invoke_program(function, program.kernel, arrays)
                            self.assertEqual(status, 0)
                            for actual, expected in zip(outputs, graph.interpret(**arrays)):
                                np.testing.assert_array_equal(actual, expected)
        x = input_tensor('x', (8,))
        graph = Kernel('nested_invariant_reset', for_loop(3, x,
            lambda i, state: for_loop(2, state, lambda j, inner, values: inner * .5 + values.sum(0, keepdims=True),
                                     captures=(state,))))
        program = program_for(graph, 'scalar')
        values = np.arange(8, dtype='f4')
        with host_function(program, 'llvm') as function:
            function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
            status, outputs = invoke_program(function, program.kernel, dict(x=values))
        self.assertEqual(status, 0)
        np.testing.assert_array_equal(outputs[0], graph.interpret(x=values)[0])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeLoopInvariantTests(unittest.TestCase):
    def test_guards_both_backends_engines_replay_and_aot(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiler = Compiler(cache_dir=root / 'cache')
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    for counted in (False, True):
                        for operation in ('sum', 'cumsum'):
                            graph = graph_for(19, counted, operation, fixed_state=True)
                            schedule = Schedule(matrix_engine=engine, state_rotation=True, workspace_reuse=True,
                                tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                            executable = compiler.build(graph, backend=backend, schedule=schedule)
                            path = root / f'{backend}-{engine}-{counted}-{operation}'
                            export_bundle(executable, path)
                            executable = OperatorBundle(path).load()
                            inputs = dict(x=guarded_copy(np.arange(19, dtype='f4')[::-1]),
                                capture=guarded_copy(np.ones(19, 'f4')), steps=guarded_copy(np.array(0, 'i4')))
                            output = guarded_empty((19,), 'f4')
                            scratch = guarded_empty((executable.workspace_bytes,), 'u1')
                            arrays = {name: value.array for name, value in inputs.items()}
                            call = executable.prepare(**arrays, outputs=(output.array,), workspace=scratch.array)
                            for count in (-3, 0, 1, 7, 2):
                                arrays['steps'][...] = count
                                arrays['capture'].fill(count)
                                expected = graph.interpret(**arrays)
                                np.testing.assert_array_equal(call()[0], expected[0])
                                for value in (*inputs.values(), output, scratch): value.check()

    def test_assertion_and_nested_regions_preserve_lazy_failures(self):
        from aks.assertions import assertion, after, KernelAssertionError
        from aks.ir import as_tensor
        from aks.runtime import Compiler
        x, values = input_tensor('x', (19,)), input_tensor('values', (19,))
        steps = input_tensor('steps', (), 'i32')
        def body(i, state, capture):
            token = assertion(as_tensor(0, 'i32'), i < 2, 'retained check', 'invariant-test')
            return after(token, state * .5 + capture.sum(0, keepdims=True))
        graph = Kernel('invariant_lazy_check', for_loop(steps, x, body, captures=(values,)))
        nested = Kernel('invariant_nested_while', for_loop(3, x,
            lambda outer, state: while_loop(lambda i, inner, capture: i < 2,
                (as_tensor(0, 'i32'), state),
                lambda i, inner, capture: (i + 1, inner * .5 + capture.sum(0, keepdims=True)),
                captures=(state,))[1]))
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary))
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    schedule = Schedule(matrix_engine=engine, state_rotation=True, workspace_reuse=True,
                        tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                    executable = compiler.build(graph, backend=backend, schedule=schedule)
                    for count in (0, 1, 3, 2):
                        arrays = dict(x=np.ones(19, 'f4'), values=np.ones(19, 'f4'), steps=np.array(count, 'i4'))
                        if count > 2:
                            with self.assertRaisesRegex(KernelAssertionError, 'retained check'): executable(**arrays)
                        else:
                            np.testing.assert_array_equal(executable(**arrays)[0], graph.interpret(**arrays)[0])
                    executable = compiler.build(nested, backend=backend, schedule=schedule)
                    arrays = dict(x=np.ones(19, 'f4'))
                    np.testing.assert_array_equal(executable(**arrays)[0], nested.interpret(**arrays)[0])


if __name__ == '__main__': unittest.main()
