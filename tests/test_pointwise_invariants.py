"""Bounded first-iteration reuse of expensive, fully demanded loop expressions."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, for_loop, input_tensor, while_loop
from aks.codegen import CEmitter, LLVMEmitter
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.loop_invariants import pointwise_candidates
from test_atomic_memory import HAVE_LLVM, host_function
from test_control_flow import walk
from test_loop_invariants import program_for
from test_source_memory import invoke_program
from test_workspace_reuse import check_plan


def make_graph(width=19, operation='exp', counted=True, varying=False, dtype='f32', static_steps=None):
    x = input_tensor('x', (width,), dtype)
    capture = input_tensor('capture', (width,), dtype)
    steps = input_tensor('steps', (), 'i32')
    def update(state, value):
        extra = getattr(state if varying else value, operation)()
        return state * .5 + extra * .125
    if counted:
        result = for_loop(steps if static_steps is None else static_steps, x,
                          lambda i, state, value: update(state, value), captures=(capture,))
    else:
        result = while_loop(lambda i, state, value, end: i < end, (steps * 0, x),
            lambda i, state, value, end: (i + 1, update(state, value)), captures=(capture, steps))[1]
    return Kernel('pointwise_' + operation + ('_for' if counted else '_while'), result)


class PointwiseInvariantTests(unittest.TestCase):
    def test_known_short_loops_keep_original_source_and_workspace(self):
        for engine in ('scalar', 'sve'):
            emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
            for operation in ('exp', 'log', 'tanh'):
                for count in (-3, 0, 1, 2):
                    graph = make_graph(operation=operation, static_steps=count)
                    program = program_for(graph, engine)
                    with patch('aks.loop_invariants.pointwise_candidates', return_value=frozenset()):
                        old = program_for(graph, engine)
                    if count <= 1:
                        self.assertEqual(program.workspace_bytes, old.workspace_bytes)
                    for emitter in emitters:
                        self.assertEqual(emitter().emit(program) == emitter().emit(old), count <= 1)

    def test_lazy_selection_both_engines_and_unchanged_state_controls(self):
        for counted in (False, True):
            for engine in ('scalar', 'sve'):
                emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                for operation in ('exp', 'log', 'tanh'):
                    for varying in (False, True):
                        graph = make_graph(operation=operation, counted=counted, varying=varying)
                        program = program_for(graph, engine)
                        with patch('aks.loop_invariants.pointwise_candidates', return_value=frozenset()):
                            old = program_for(graph, engine)
                        check_plan(self, program.workspace_plan)
                        for emitter in emitters:
                            self.assertEqual(emitter().emit(program) != emitter().emit(old), not varying)
                        if not varying:
                            self.assertGreater(sum(i.op == 'if' for i in walk(program.body)),
                                               sum(i.op == 'if' for i in walk(old.body)))

    def test_snapshot_budget_aliases_downstream_preference_and_partial_demand(self):
        a, b = input_tensor('capture_0', (19,)), input_tensor('capture_1', (19,))
        graph = Kernel('aliased_budget', a.exp() + b.log())
        selected = pointwise_candidates(graph.nodes, (), (), {a: (0, 'f32'), b: (0, 'f32')})
        self.assertEqual(len(selected), 1)
        self.assertEqual(next(iter(selected)).op, 'log')
        self.assertEqual(len(pointwise_candidates(graph.nodes, (), (), {a: (0, 'f32'), b: (128, 'f32')})), 2)
        nested = Kernel('nested_costly', a.exp().log())
        self.assertEqual({n.op for n in pointwise_candidates(nested.nodes, (), (), {a: (0, 'f32')})}, {'log'})
        partial = Kernel('partial_costly', a.exp()[::2])
        self.assertFalse(pointwise_candidates(partial.nodes, (), (), {a: (0, 'f32')}))
        self.assertFalse(pointwise_candidates(graph.nodes, (), (), {}))
        small = input_tensor('capture_0', (1,))
        expanded = Kernel('expanded_costly', small.broadcast_to((1024,)).exp())
        self.assertFalse(pointwise_candidates(expanded.nodes, (), (), {small: (0, 'f32')}))

    def test_checked_dependencies_zero_width_and_scalar_controls_are_unchanged(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        x, capture = input_tensor('x', (19,)), input_tensor('capture', (19,))
        def body(i, state, value):
            check = assertion(as_tensor(0, 'i32'), i < 2, 'pointwise check', 'pointwise-test')
            return state + after(check, value).exp()
        graphs = [Kernel('checked_pointwise', for_loop(3, x, body, captures=(capture,))),
                  make_graph(0), make_graph(1)]
        for graph in graphs:
            for engine in ('scalar', 'sve'):
                program = program_for(graph, engine)
                with patch('aks.loop_invariants.pointwise_candidates', return_value=frozenset()):
                    old = program_for(graph, engine)
                emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                for emitter in emitters: self.assertEqual(emitter().emit(program), emitter().emit(old))

    @unittest.skipUnless(HAVE_LLVM, 'host LLVM required')
    def test_host_zero_one_multiple_trips_signed_zero_special_values_and_replay(self):
        for counted in (False, True):
            for dtype in ('f32', 'f64'):
                for operation in ('exp', 'log', 'tanh'):
                    graph = make_graph(8, operation, counted, dtype=dtype)
                    program = program_for(graph, 'scalar')
                    with patch('aks.loop_invariants.pointwise_candidates', return_value=frozenset()):
                        old = program_for(graph, 'scalar')
                    with host_function(program, 'llvm') as fn, host_function(old, 'llvm') as baseline:
                        for function, lowered in ((fn, program), (baseline, old)):
                            function.workspace_owner = np.empty((lowered.workspace_bytes + 7) // 8, 'f8')
                        for count in (-2, 0, 1, 5, 2):
                            arrays = dict(x=np.full(8, -0., dtype='f4' if dtype == 'f32' else 'f8'),
                                capture=np.array([-.0, .0, .25, 1., -1., np.inf, -np.inf, np.nan],
                                                 dtype='f4' if dtype == 'f32' else 'f8'), steps=np.array(count, 'i4'))
                            arrays['capture'][2] *= count
                            status, values = invoke_program(fn, program.kernel, arrays)
                            before_status, before = invoke_program(baseline, old.kernel, arrays)
                            self.assertEqual((status, before_status), (0, 0))
                            np.testing.assert_array_equal(values[0], before[0])
                            np.testing.assert_array_equal(np.signbit(values[0][values[0] == 0]),
                                                          np.signbit(before[0][before[0] == 0]))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativePointwiseInvariantTests(unittest.TestCase):
    def test_known_short_loops_avoid_cache_and_preserve_binaries(self):
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary) / 'cache')
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    schedule = Schedule(matrix_engine=engine, state_rotation=True, workspace_reuse=True,
                        tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                    for operation in ('exp', 'log', 'tanh'):
                        for count in (-3, 0, 1):
                            graph = make_graph(operation=operation, static_steps=count)
                            with patch('aks.loop_invariants.pointwise_candidates', return_value=frozenset()):
                                baseline = compiler.build(graph, backend=backend, schedule=schedule)
                            candidate = compiler.build(graph, backend=backend, schedule=schedule)
                            self.assertEqual(candidate.metadata['library_sha256'], baseline.metadata['library_sha256'])
                            self.assertEqual(candidate.workspace_bytes, baseline.workspace_bytes)
                            arrays = dict(x=np.linspace(-1, 1, 19, dtype='f4'),
                                          capture=np.linspace(.125, 2, 19, dtype='f4'))
                            np.testing.assert_allclose(candidate(**arrays)[0], graph.interpret(**arrays)[0],
                                                       rtol=3e-5, atol=1e-6)

    def test_backends_engines_guards_replay_nested_entries_and_aot(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary) / 'cache')
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    schedule = Schedule(matrix_engine=engine, state_rotation=True, workspace_reuse=True,
                        tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                    for counted in (False, True):
                        for operation in ('exp', 'log', 'tanh'):
                            graph = make_graph(19, operation, counted)
                            with patch('aks.loop_invariants.pointwise_candidates', return_value=frozenset()):
                                baseline = compiler.build(graph, backend=backend, schedule=schedule)
                            candidate = compiler.build(graph, backend=backend, schedule=schedule)
                            path = Path(temporary) / f'{backend}-{engine}-{counted}-{operation}'
                            export_bundle(candidate, path)
                            with patch('subprocess.run', side_effect=AssertionError('AOT recompiled')):
                                candidate = OperatorBundle(path).load()
                            inputs = dict(x=guarded_copy(np.full(19, -0., 'f4')),
                                capture=guarded_copy(np.linspace(.125, 1, 19, dtype='f4')[::-1]),
                                steps=guarded_copy(np.array(0, 'i4')))
                            arrays = {name: value.array for name, value in inputs.items()}
                            outputs = [guarded_empty((19,), 'f4') for _ in range(2)]
                            work = [guarded_empty((exe.workspace_bytes,), 'u1') for exe in (baseline, candidate)]
                            calls = [exe.prepare(**arrays, outputs=(output.array,), workspace=scratch.array)
                                     for exe, output, scratch in zip((baseline, candidate), outputs, work)]
                            for count in (-3, 0, 1, 8, 2):
                                arrays['steps'][...] = count
                                arrays['capture'][:] = np.linspace(.125, 1 + abs(count), 19, dtype='f4')
                                before, actual = (call()[0] for call in calls)
                                np.testing.assert_array_equal(actual, before)
                                np.testing.assert_allclose(actual, graph.interpret(**arrays)[0], rtol=3e-5, atol=1e-6)
                                for value in (*inputs.values(), *outputs, *work): value.check()
                    x = input_tensor('x', (19,))
                    graph = Kernel('nested_pointwise_entries', for_loop(3, x,
                        lambda i, state: for_loop(2, state, lambda j, inner, value: inner * .5 + value.tanh(),
                                                 captures=(state,))))
                    with patch('aks.loop_invariants.pointwise_candidates', return_value=frozenset()):
                        baseline = compiler.build(graph, backend=backend, schedule=schedule)
                    candidate = compiler.build(graph, backend=backend, schedule=schedule)
                    for sign in (1, -1):
                        arrays = dict(x=np.linspace(-1, 1, 19, dtype='f4') * sign)
                        np.testing.assert_array_equal(candidate(**arrays)[0], baseline(**arrays)[0])


if __name__ == '__main__': unittest.main()
