"""Reuse private capture values without aliasing mutable state or public buffers."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, arange, cond, for_loop, input_tensor, while_loop
from aks.arm import lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.assertions import after
from aks.codegen import CEmitter, LLVMEmitter
from aks.ir import as_tensor
from aks.lowering import Lowerer, lower
from aks.source_memory import buffer_input, memory_operation
from test_atomic_memory import HAVE_LLVM, host_function
from test_source_memory import invoke_program
from test_workspace_reuse import check_plan


def capture_graph(kind='for', width=19, dtype='f32', computed=False):
    x = input_tensor('x', (width,), dtype)
    steps, inner = input_tensor('steps', (), 'i32'), input_tensor('inner', (), 'i32')
    flag = input_tensor('flag', (), 'bool')
    def outer(i, state, limit, selected):
        source = state + (1 if dtype == 'i32' else .125) if computed else state
        def blend(value, capture):
            return (value >> 1) + (capture >> 2) if dtype == 'i32' else value * .5 + capture * .25
        if kind == 'for':
            return for_loop(limit, state, lambda j, value, capture: blend(value, capture), captures=(source,))
        if kind == 'while':
            return while_loop(lambda j, value, capture, end: j < end, (as_tensor(0, 'i32'), state),
                lambda j, value, capture, end: (j + 1, blend(value, capture)), captures=(source, limit))[1]
        return cond(selected, lambda capture: (capture >> 1) if dtype == 'i32' else capture * .5,
                    lambda capture: (capture >> 2) if dtype == 'i32' else capture * .25, captures=(source,))
    return Kernel('capture_reuse_' + kind, for_loop(steps, x, outer, captures=(inner, flag)))


def snapshot_graph(width=19):
    ref = buffer_input('buffer', (width,))
    steps = input_tensor('steps', (), 'i32')
    index = arange(width)
    snapshot = memory_operation(as_tensor(0, 'i32'), ref, index, operation='read', mask=index >= 0)
    def body(i, state, original, buffer):
        token = memory_operation(as_tensor(0, 'i32'), buffer, index, state + 10,
                                 operation='write', mask=index >= 0)
        return after(token, state * .5 + original * .25)
    return Kernel('capture_reuse_snapshot', for_loop(steps, snapshot, body, captures=(snapshot, ref)))


def program_for(graph, engine, reuse=True, rotation=True):
    schedule = Schedule(matrix_engine=engine, workspace_reuse=reuse, state_rotation=rotation,
                        tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
    if engine == 'scalar': return lower(graph, schedule)
    return lower_sve(graph, schedule, Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))


def inputs_for(graph, steps, inner, flag):
    dtype = next(n for n in graph.inputs if n.attr('name') == 'x').dtype
    values = np.arange(1, 1 + graph.outputs[0].shape[0], dtype='i4') if dtype.value == 'i32' else np.arange(1, 1 + graph.outputs[0].shape[0], dtype='f4') / 8
    arrays = dict(x=values.astype(dtype.numpy_name)[::-1], steps=np.array(steps, 'i4'),
                  inner=np.array(inner, 'i4'), flag=np.array(flag))
    return {n.attr('name'): arrays[n.attr('name')] for n in graph.inputs}


class CaptureReuseTests(unittest.TestCase):
    def test_narrow_storage_and_external_values_keep_copy_boundaries(self):
        lowerer = object.__new__(Lowerer)
        for dtype, storage in (('f32', 'f32'), ('f64', 'f64'), ('i32', 'i32'),
                               ('f16', 'f32'), ('bf16', 'f32'), ('i8', 'i32'), ('u8', 'i32'), ('bool', 'i32')):
            source, parameter = input_tensor('source', (19,), dtype), input_tensor('capture', (19,), dtype)
            lowerer.materialized = {}
            self.assertFalse(lowerer.reuse_capture(parameter, source))
            lowerer.materialized[source] = (64, storage)
            self.assertEqual(lowerer.reuse_capture(parameter, source), dtype == storage)
            if dtype == storage: self.assertEqual(lowerer.materialized[parameter], (64, storage))

    def test_nested_regions_reduce_storage_with_rotation_and_liveness(self):
        for kind in ('for', 'while', 'if'):
            for dtype in ('f32', 'i32'):
                for engine in ('scalar', 'sve'):
                    graph = capture_graph(kind, dtype=dtype)
                    for reuse in (False, True):
                        for rotation in (False, True):
                            program = program_for(graph, engine, reuse, rotation)
                            with patch.object(Lowerer, 'reuse_capture', return_value=False):
                                baseline = program_for(graph, engine, reuse, rotation)
                            self.assertLessEqual(program.workspace_bytes, baseline.workspace_bytes)
                            reserved = lambda p: p.workspace_plan['original_bytes'] if p.workspace_plan else p.workspace_bytes
                            self.assertLess(reserved(program), reserved(baseline))
                            if reuse: check_plan(self, program.workspace_plan)
                            emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                            for emitter in emitters: emitter().emit(program)
        for dtype, computed in (('f16', False), ('bf16', False), ('f32', True)):
            graph = capture_graph(dtype=dtype, computed=computed)
            for engine in ('scalar', 'sve'):
                program = program_for(graph, engine)
                with patch.object(Lowerer, 'reuse_capture', return_value=False):
                    baseline = program_for(graph, engine)
                emitters = (CEmitter, LLVMEmitter) if engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                for emitter in emitters: self.assertEqual(emitter().emit(program), emitter().emit(baseline))

    @unittest.skipUnless(HAVE_LLVM, 'host LLVM required')
    def test_zero_trips_branches_and_rotating_parent_values(self):
        for kind in ('for', 'while', 'if'):
            for dtype in ('f32', 'f64', 'i32'):
                graph = capture_graph(kind, dtype=dtype)
                for reuse in (False, True):
                    for rotation in (False, True):
                        program = program_for(graph, 'scalar', reuse, rotation)
                        with host_function(program, 'llvm') as function:
                            function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                            for outer, inner, flag in ((0, 3, True), (3, 0, False), (2, 1, True), (3, 4, False), (1, 2, True)):
                                arrays = inputs_for(graph, outer, inner, flag)
                                status, outputs = invoke_program(function, graph, arrays)
                                self.assertEqual(status, 0)
                                np.testing.assert_array_equal(outputs[0], graph.interpret(**arrays)[0])

    @unittest.skipUnless(HAVE_LLVM, 'host LLVM required')
    def test_snapshot_is_not_reloaded_after_reference_writes(self):
        graph = snapshot_graph()
        for rotation in (False, True):
            program = program_for(graph, 'scalar', rotation=rotation)
            with host_function(program, 'llvm') as function:
                function.workspace_owner = np.empty((program.workspace_bytes + 7) // 8, 'f8')
                for count in (0, 1, 3, 2):
                    arrays = dict(buffer=np.arange(19, dtype='f4') / 8, steps=np.array(count, 'i4'))
                    reference = {k: v.copy() for k, v in arrays.items()}
                    expected = graph.interpret(**reference)
                    status, outputs = invoke_program(function, graph, arrays)
                    self.assertEqual(status, 0)
                    np.testing.assert_array_equal(outputs[0], expected[0])
                    np.testing.assert_array_equal(arrays['buffer'], reference['buffer'])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeCaptureReuseTests(unittest.TestCase):
    def test_private_captures_aot_guards_replay_and_reference_writes(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiler = Compiler(cache_dir=root / 'cache')
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    graphs = [capture_graph(kind, dtype=dtype) for kind in ('for', 'while', 'if')
                              for dtype in ('f32', 'i32')] + [snapshot_graph()]
                    for index, graph in enumerate(graphs):
                        schedule = Schedule(matrix_engine=engine, workspace_reuse=True, state_rotation=True,
                            tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                        executable = compiler.build(graph, backend=backend, schedule=schedule)
                        directory = root / f'{backend}-{engine}-{index}'
                        export_bundle(executable, directory)
                        executable = OperatorBundle(directory).load()
                        snapshot = index == len(graphs) - 1
                        initial = dict(buffer=np.arange(19, dtype='f4') / 8, steps=np.array(0, 'i4')) if snapshot else inputs_for(graph, 0, 0, False)
                        guards = {name: guarded_copy(value) for name, value in initial.items()}
                        arrays = {name: value.array for name, value in guards.items()}
                        output = guarded_empty(graph.outputs[0].shape, graph.outputs[0].dtype.numpy_name)
                        scratch = guarded_empty((executable.workspace_bytes,), 'u1')
                        call = executable.prepare(**arrays, outputs=(output.array,), workspace=scratch.array)
                        for outer, inner, flag in ((0, 3, True), (3, 0, False), (2, 1, True), (3, 4, False), (1, 2, True)):
                            fresh = dict(buffer=np.arange(19, dtype='f4') * (outer + 1) / 8, steps=np.array(outer, 'i4')) if snapshot else inputs_for(graph, outer, inner, flag)
                            for name, value in fresh.items(): arrays[name][...] = value
                            reference = {name: value.copy() for name, value in arrays.items()}
                            expected = graph.interpret(**reference)[0]
                            np.testing.assert_array_equal(call()[0], expected)
                            if snapshot: np.testing.assert_array_equal(arrays['buffer'], reference['buffer'])
                            for value in (*guards.values(), output, scratch): value.check()


if __name__ == '__main__': unittest.main()
