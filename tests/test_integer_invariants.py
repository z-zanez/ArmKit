"""Total integer semantics remain exact when invariant reductions are reused."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, for_loop, input_tensor, while_loop
from aks.ir import as_tensor
from aks.integer import INTEGER_OPS
from aks.loop_invariants import _PURE
from aks.codegen import CEmitter, LLVMEmitter
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from test_atomic_memory import HAVE_LLVM, host_function
from test_control_flow import walk
from test_integer_language import cases, reference, wrap
from test_loop_invariants import program_for
from test_source_memory import invoke_program
from test_workspace_reuse import check_plan


def integer_graph(dtype='i32', counted=True, width=19, varying=False):
    x = input_tensor('x', (width,), 'i32')
    a, b = input_tensor('a', (width,), dtype), input_tensor('b', (width,), dtype)
    steps = input_tensor('steps', (), 'i32')
    def update(state, left, right):
        left = state.cast(dtype) if varying else left
        terms = (left // right, left % right, left & right, left | right,
                 left ^ right, ~left, left << right, left >> right)
        total = terms[0].sum(0, keepdims=True)
        for term in terms[1:]: total = total + term.sum(0, keepdims=True)
        return state + total
    if counted:
        result = for_loop(steps, x, lambda i, state, left, right: update(state, left, right), captures=(a, b))
    else:
        def condition(i, state, left, right, end):
            left = state.cast(dtype) if varying else left
            return (i < end) & (left & right).sum(0).ne(17)
        result = while_loop(condition, (as_tensor(0, 'i32'), x),
            lambda i, state, left, right, end: (i + 1, update(state, left, right)), captures=(a, b, steps))[1]
    return Kernel('integer_invariants_' + ('for' if counted else 'while'), result)


def inputs_for(dtype, width=19):
    numpy_dtype = {'i8': 'i1', 'u8': 'u1', 'i32': 'i4'}[dtype]
    a, b = cases(numpy_dtype)
    left, right = np.resize(a.ravel(), width)[::-1].copy(), np.resize(b.ravel(), width)
    left[0], right[0] = np.iinfo(numpy_dtype).min, -1 if dtype != 'u8' else 255
    right[1] = 0
    return dict(x=(np.arange(width, dtype='i8') * 987654319).astype('i4'),
                a=left, b=right, steps=np.array(0, 'i4'))


def expected(arrays, counted):
    terms = reference(arrays['a'], arrays['b'])
    delta = wrap(sum(int(t.sum(dtype='i8')) for t in terms), 'i4')
    count = max(int(arrays['steps']), 0)
    if not counted and wrap(int(terms[2].sum(dtype='i8')), 'i4') == 17: count = 0
    return (arrays['x'].astype('i8') + count * delta).astype('i4')


class IntegerInvariantTests(unittest.TestCase):
    def test_all_integer_operations_propagate_invariance_without_changing_controls(self):
        for counted in (False, True):
            for engine in ('scalar', 'sve'):
                for varying in (False, True):
                    graph = integer_graph(counted=counted, varying=varying)
                    program = program_for(graph, engine)
                    with patch('aks.loop_invariants._PURE', _PURE - INTEGER_OPS):
                        baseline = program_for(graph, engine)
                    emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                    for emitter in emitters:
                        self.assertEqual(emitter().emit(program) != emitter().emit(baseline), not varying)
                    if not varying:
                        self.assertGreater(sum(i.op == 'if' for i in walk(program.body)),
                                           sum(i.op == 'if' for i in walk(baseline.body)))
                    check_plan(self, program.workspace_plan)

    @unittest.skipUnless(HAVE_LLVM, 'host LLVM required')
    def test_independent_integer_oracle_zero_trips_and_changed_inputs(self):
        for dtype in ('i8', 'u8', 'i32'):
            for counted in (False, True):
                graph = integer_graph(dtype, counted)
                program = program_for(graph, 'scalar')
                with host_function(program, 'llvm') as function:
                    function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                    arrays = inputs_for(dtype)
                    for count in (-2, 0, 1, 7, 2):
                        arrays['steps'][...] = count
                        arrays['b'][...] = np.roll(arrays['b'], 1)
                        arrays['b'][0], arrays['b'][1] = (-1 if dtype != 'u8' else 255), 0
                        status, outputs = invoke_program(function, graph, arrays)
                        self.assertEqual(status, 0)
                        np.testing.assert_array_equal(outputs[0], expected(arrays, counted))
                        np.testing.assert_array_equal(graph.interpret(**arrays)[0], expected(arrays, counted))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeIntegerInvariantTests(unittest.TestCase):
    def test_total_integer_semantics_both_backends_engines_and_aot(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiler = Compiler(cache_dir=root / 'cache')
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    for dtype in ('i8', 'u8', 'i32'):
                        for counted in (False, True):
                            graph = integer_graph(dtype, counted)
                            schedule = Schedule(matrix_engine=engine, state_rotation=True, workspace_reuse=True,
                                tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                            executable = compiler.build(graph, backend=backend, schedule=schedule)
                            path = root / f'{backend}-{engine}-{dtype}-{counted}'
                            export_bundle(executable, path)
                            executable = OperatorBundle(path).load()
                            inputs = {name: guarded_copy(value) for name, value in inputs_for(dtype).items()}
                            arrays = {name: value.array for name, value in inputs.items()}
                            output = guarded_empty((19,), 'i4')
                            scratch = guarded_empty((executable.workspace_bytes,), 'u1')
                            call = executable.prepare(**arrays, outputs=(output.array,), workspace=scratch.array)
                            for count in (-2, 0, 1, 7, 2):
                                arrays['steps'][...] = count
                                arrays['b'][...] = np.roll(arrays['b'], 1)
                                arrays['b'][0], arrays['b'][1] = (-1 if dtype != 'u8' else 255), 0
                                np.testing.assert_array_equal(call()[0], expected(arrays, counted))
                                for value in (*inputs.values(), output, scratch): value.check()


if __name__ == '__main__': unittest.main()
