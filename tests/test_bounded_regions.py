"""Bounded row intermediates inside ordinary loops, with paired numerics."""
from contextlib import nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Buffer, Kernel, Schedule, for_loop, input_tensor, kernel, load_block, store_block


def source_normalize(a: Buffer, b: Buffer, output: Buffer, count, limit, enabled, matrix=False):
    if enabled:
        value = load_block(a, (0, 0), a.shape)
        remaining = count
        while remaining > 0:
            assert remaining <= limit, 'bounded normalization'
            if matrix:
                weight = load_block(b, (0, 0), b.shape)
                value = value.cast('bf16') @ weight
            p = (value - value.max(1, keepdims=True)).exp()
            value = p / p.sum(1, keepdims=True)
            remaining = remaining - 1
        store_block(a, (0, 0), 0, block_shape=a.shape)
        store_block(output, (0, 0), value)


def source_projection(a: Buffer, b: Buffer, c: Buffer, output: Buffer, count):
    value = load_block(a, (0, 0), a.shape)
    for i in range(count):
        weight = load_block(b, (0, 0), b.shape)
        projection = load_block(c, (0, 0), c.shape)
        z = value.cast('bf16') @ weight
        p = (z - z.max(1, keepdims=True)).exp()
        value = (p / p.sum(1, keepdims=True)).cast('bf16') @ projection
    store_block(output, (0, 0), value)


def recurrence(rows=17, width=129, kind='softmax', matrix=False, escape=False, order='ordered'):
    x = input_tensor('x', (rows, width))
    b = input_tensor('b', (width, width), 'bf16')
    count = input_tensor('count', (), 'i32')
    def body(i, state, weight):
        z = state.cast('bf16') @ weight if matrix else state
        if kind == 'softmax':
            p = (z - z.max(1, keepdims=True)).exp()
        else:
            p = (z * .01).sin().exp()
        output = p / p.sum(1, keepdims=True, order=order)
        return output + p if escape else output
    return Kernel('bounded_recurrence', for_loop(count, x, body, captures=(b,)))


def schedule(matrix):
    return (Schedule(matrix_engine='sme', bf16_mode='sme-standard', workspace_reuse=True,
                     state_rotation=True) if matrix else
            Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True, state_rotation=True))


def previous():
    return patch('aks.bounded_regions.lower_island', return_value=None)


class BoundedRegionTests(unittest.TestCase):
    def test_matrix_projection_source_compiles(self):
        from aks.arm import lower_sme
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from aks.source_memory import buffer_input
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        from llvmlite import binding
        for rows, width in ((17, 33), (32, 64), (64, 129)):
            graph = kernel(source_projection).trace(buffer_input('a', (rows, width)),
                buffer_input('b', (width, width), 'bf16'), buffer_input('c', (width, width), 'bf16'),
                buffer_input('output', (rows, width)), input_tensor('count', (), 'i32'))
            program = lower_sme(graph, schedule(True), TARGET)
            self.assertTrue(any(i.op == 'arm_mopa_bf16' for i in walk(program.body)))
            ArmCEmitter().emit(program)
            binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    def test_standalone_vector_sources_are_unchanged(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from test_auto_schedule import TARGET
        for width in (33, 129):
            x = input_tensor('x', (17, width))
            p = (x - x.max(1, keepdims=True)).exp()
            graph = Kernel('standalone', (p / p.sum(1, keepdims=True), p.max(1)))
            with previous():
                before = lower_sve(graph, schedule(False), TARGET)
            after = lower_sve(graph, schedule(False), TARGET)
            self.assertEqual(before.workspace_bytes, after.workspace_bytes)
            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                self.assertEqual(emitter().emit(before), emitter().emit(after))

    def test_completed_effect_wrappers_in_source(self):
        from aks.arm import lower_sme, lower_sve
        from aks.source_memory import buffer_input
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        for matrix in (False, True):
            graph = kernel(source_normalize).trace(buffer_input('a', (17, 129)),
                buffer_input('b', (129, 129), 'bf16'), buffer_input('output', (17, 129)),
                input_tensor('count', (), 'i32'), input_tensor('limit', (), 'i32'),
                input_tensor('enabled', (), 'bool'), matrix=matrix)
            program = (lower_sme if matrix else lower_sve)(graph, schedule(matrix), TARGET)
            self.assertTrue(any(i.attrs.get('bounded_row_island') or i.attrs.get('region_matrix_epilogue')
                                for i in walk(program.body)))

    def test_codegen_and_workspace_are_bounded(self):
        from aks.arm import lower_sme, lower_sve
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        from llvmlite import binding
        for matrix in (False, True):
            for kind in ('softmax', 'nested'):
                graph = recurrence(kind=kind, matrix=matrix)
                lower = lower_sme if matrix else lower_sve
                with previous():
                    before = lower(graph, schedule(matrix), TARGET)
                after = lower(graph, schedule(matrix), TARGET)
                self.assertTrue(any(i.attrs.get('bounded_row_island') or i.attrs.get('region_matrix_epilogue')
                                    for i in walk(after.body)))
                print('WORKSPACE', matrix, kind, before.workspace_bytes, after.workspace_bytes, flush=True)
                self.assertLessEqual(after.workspace_bytes, before.workspace_bytes)
                if not matrix:
                    self.assertLess(after.workspace_bytes, before.workspace_bytes)
                ArmCEmitter().emit(after)
                binding.parse_assembly(ArmLLVMEmitter().emit(after)).verify()

    def test_cross_row_and_transposed_consumers_keep_fallback(self):
        from aks.arm import lower_sve
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        x = input_tensor('x', (17, 17))
        count = input_tensor('count', (), 'i32')
        for mode in ('transpose', 'other_axis'):
            def body(i, state):
                p = state.exp()
                return p.T / p.sum(1, keepdims=True) if mode == 'transpose' else p / p.sum(0, keepdims=True)
            graph = Kernel('fallback', for_loop(count, x, body))
            after = lower_sve(graph, schedule(False), TARGET)
            self.assertFalse(any(i.attrs.get('bounded_row_island') for i in walk(after.body)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeBoundedRegionTests(unittest.TestCase):
    def test_matrix_normalization_projection_with_interleaved_views(self):
        import numpy as np
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        from contextlib import ExitStack
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'bounded-projection')
        rng = np.random.default_rng(261024)
        for backend in ('llvm', 'c'):
            for rows, width in ((17, 33), (32, 64), (64, 129)):
                a = rng.normal(0, .1, (rows, width)).astype('f4')
                b, c = [rng.normal(0, .1, (width, width)).astype(bfloat16_dtype()) for _ in range(2)]
                count = np.array(0, 'i4')
                with ExitStack() as stack:
                    calls, outputs = [], []
                    for enabled in (False, True):
                        output = np.empty_like(a)
                        with nullcontext() if enabled else previous():
                            entry = stack.enter_context(jit(source_projection, compiler=compiler, backend=backend))
                            call = stack.enter_context(entry.prepare(a, b, c, output, count))
                        self.assertTrue(all(s.matrix_engine == 'sme' for s in call.compiled.stage_schedules))
                        calls.append(call)
                        outputs.append(output)
                    for steps in (0, 1, 3):
                        count[...] = steps
                        a[...] = rng.normal(0, .1, a.shape)
                        for call in calls:
                            call()
                        np.testing.assert_array_equal(*outputs)
                        expected = a.astype('f8')
                        for _ in range(steps):
                            z = expected.astype(bfloat16_dtype()).astype('f8') @ b.astype('f8')
                            p = np.exp(z - z.max(1, keepdims=True))
                            expected = (p / p.sum(1, keepdims=True)).astype(bfloat16_dtype()).astype('f8') @ c.astype('f8')
                        np.testing.assert_allclose(outputs[1], expected, rtol=.005, atol=3e-5)

    def test_source_effect_order_and_failure_prefix(self):
        import numpy as np
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'bounded-source'
        compiler = Compiler(cache_dir=root / 'cache')
        for backend in ('llvm', 'c'):
            for matrix in (False, True):
                for enabled, count, limit in ((False, 3, 3), (True, 0, 3),
                                               (True, 3, 3), (True, 3, 2)):
                    pairs = []
                    for optimized in (False, True):
                        a = np.full((17, 129), .2, 'f4')
                        b = np.eye(129).astype(bfloat16_dtype())
                        out = np.full_like(a, -1)
                        with nullcontext() if optimized else previous():
                            with jit(source_normalize, compiler=compiler, backend=backend) as entry:
                                with entry.prepare(a, b, out, np.array(count, 'i4'), np.array(limit, 'i4'),
                                                   np.array(enabled, '?'), matrix=matrix) as call:
                                    if enabled and count > limit:
                                        with self.assertRaises(Exception):
                                            call()
                                    else:
                                        call()
                        pairs.append((a, out))
                    for left, right in zip(*pairs):
                        np.testing.assert_array_equal(left, right)
                    if enabled and count <= limit:
                        np.testing.assert_array_equal(pairs[1][0], 0)
                        np.testing.assert_allclose(pairs[1][1], 1/129 if count else .2, rtol=2e-6)
                    else:
                        np.testing.assert_array_equal(pairs[1][0], np.float32(.2))
                        np.testing.assert_array_equal(pairs[1][1], -1)

    def test_loops_tails_changed_inputs_and_special_values(self):
        import numpy as np
        from aks import bfloat16_dtype, OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'bounded-regions'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(20261024)
        for backend in ('llvm', 'c'):
            for matrix in (False, True):
                for kind in ('softmax', 'nested'):
                    graph = recurrence(kind=kind, matrix=matrix)
                    executables = []
                    for enabled in (False, True):
                        with nullcontext() if enabled else previous():
                            exe = compiler.build(graph, backend=backend, schedule=schedule(matrix))
                        directory = root / f'{backend}-{matrix}-{kind}-{enabled}'
                        export_bundle(exe, directory)
                        executables.append(OperatorBundle(directory).load())
                    inputs = dict(x=guarded_copy(rng.normal(0, .2, (17, 129)).astype('f4')),
                                  count=guarded_copy(np.array(0, 'i4')))
                    inputs['b'] = guarded_copy(rng.normal(0, .02, (129, 129)).astype(bfloat16_dtype()))
                    arrays = {key: value.array for key, value in inputs.items()}
                    outputs = [guarded_empty((17, 129), 'f4') for _ in executables]
                    workspaces = [guarded_empty((e.workspace_bytes,), 'u1') for e in executables]
                    calls = [e.prepare(**arrays, outputs=(o.array,), workspace=w.array)
                             for e, o, w in zip(executables, outputs, workspaces)]
                    for count in (0, 1, 3, 2):
                        arrays['count'][...] = count
                        arrays['x'][...] = rng.normal(0, .2, (17, 129))
                        for call in calls:
                            call()
                        np.testing.assert_array_equal(outputs[0].array, outputs[1].array)
                        expected, = graph.interpret(**arrays)
                        np.testing.assert_allclose(outputs[1].array, expected, rtol=.005, atol=3e-5)
                        for value in (*inputs.values(), *outputs, *workspaces):
                            value.check()
                    arrays['x'][0, 0] = np.nan
                    arrays['x'][1, 0] = np.inf
                    arrays['x'][2, 0] = -np.inf
                    for call in calls:
                        call()
                    np.testing.assert_array_equal(outputs[0].array, outputs[1].array)


if __name__ == '__main__':
    unittest.main()
