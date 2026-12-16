"""Reassociated sums compose with bounded row-local intermediates."""
from contextlib import nullcontext
import os
from pathlib import Path
import unittest

from aks import Buffer, Kernel, Schedule, for_loop, input_tensor, load_block, store_block
from test_bounded_regions import previous


def source(a: Buffer, out: Buffer, count, order='reassociated'):
    value = load_block(a, (0, 0), a.shape)
    for i in range(count):
        p = (value - value.max(1, keepdims=True)).exp()
        value = p / p.sum(1, keepdims=True, order=order)
    store_block(out, (0, 0), value)


def recurrence(rows=17, width=129, kind='softmax', keepdims=True, matrix=False):
    x = input_tensor('x', (rows, width))
    weight = input_tensor('weight', (width, width), 'bf16')
    count = input_tensor('count', (), 'i32')
    def body(i, state, b):
        z = state.cast('bf16') @ b if matrix else state
        p = (z - z.max(1, keepdims=True)).exp() if kind == 'softmax' else (z * .01).sin().exp()
        total = p.sum(1, keepdims=keepdims, order='reassociated')
        if not keepdims:
            total = total.reshape(rows, 1)
        return p / total
    return Kernel('reassociated_region', for_loop(count, x, body, captures=(weight,)))


def schedule(matrix=False, width=32):
    return (Schedule(matrix_engine='sme', bf16_mode='sme-standard',
                     workspace_reuse=True, state_rotation=True) if matrix else
            Schedule(matrix_engine='sve', tile=(1, width, 1),
                     workspace_reuse=True, state_rotation=True))


class ReassociatedRegionTests(unittest.TestCase):
    def test_source_loop_carried_effect_token_allows_fusion(self):
        from aks import kernel
        from aks.arm import lower_sve
        from aks.source_memory import buffer_input
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        for order in ('ordered', 'reassociated'):
            graph = kernel(source).trace(buffer_input('a', (17, 33)),
                buffer_input('out', (17, 33)), input_tensor('count', (), 'i32'), order=order)
            program = lower_sve(graph, schedule(), TARGET)
            selected = any(i.attrs.get('bounded_row_island') for i in walk(program.body))
            self.assertEqual(selected, order == 'reassociated')
            if order == 'ordered':
                from aks.arm_codegen import ArmLLVMEmitter
                with previous():
                    old = lower_sve(graph, schedule(), TARGET)
                self.assertEqual(ArmLLVMEmitter().emit(program), ArmLLVMEmitter().emit(old))

    def test_view_and_cross_row_boundaries(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import ArmLLVMEmitter
        from test_auto_schedule import TARGET
        from llvmlite import binding
        x = input_tensor('x', (17, 17))
        count = input_tensor('count', (), 'i32')
        for transpose in (False, True):
            def body(i, state):
                p = state.exp()
                return (p.T if transpose else p) / p.sum(0, keepdims=True, order='reassociated')
            graph = Kernel('cross_row', for_loop(count, x, body))
            with previous():
                before = lower_sve(graph, schedule(), TARGET)
            after = lower_sve(graph, schedule(), TARGET)
            self.assertEqual(ArmLLVMEmitter().emit(before), ArmLLVMEmitter().emit(after))
        graph = recurrence(keepdims=False)
        binding.parse_assembly(ArmLLVMEmitter().emit(lower_sve(graph, schedule(), TARGET))).verify()

    def test_bounded_tree_and_valid_ir(self):
        from aks.arm import lower_sve, lower_sme
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from test_auto_schedule import TARGET
        from test_region_sme import walk
        from llvmlite import binding
        for matrix in (False, True):
            for width in (7, 33, 129, 256):
                graph = recurrence(width=width, matrix=matrix)
                lower = lower_sme if matrix else lower_sve
                with previous():
                    before = lower(graph, schedule(matrix), TARGET)
                after = lower(graph, schedule(matrix), TARGET)
                ops = tuple(walk(after.body))
                self.assertTrue(any(i.attrs.get('bounded_row_island') for i in ops))
                self.assertTrue(any(i.op == 'arm_horizontal_tree_sum' for i in ops))
                self.assertLess(after.workspace_bytes, before.workspace_bytes)
                ArmCEmitter().emit(after)
                binding.parse_assembly(ArmLLVMEmitter().emit(after)).verify()

    def test_explicit_ordered_codegen_is_unchanged(self):
        from unittest.mock import patch
        from aks.arm import lower_sve
        from aks.arm_codegen import ArmLLVMEmitter, ArmCEmitter
        from aks.bounded_regions import cached_row_nodes
        from test_bounded_regions import recurrence as ordered
        from test_auto_schedule import TARGET
        def old_cache(*args, **kwargs):
            kwargs['allow_reassociated'] = False
            return cached_row_nodes(*args, **kwargs)
        for width in (33, 129):
            graph = ordered(width=width)
            with patch('aks.bounded_regions.cached_row_nodes', old_cache):
                before = lower_sve(graph, schedule(), TARGET)
            after = lower_sve(graph, schedule(), TARGET)
            for emitter in (ArmLLVMEmitter, ArmCEmitter):
                self.assertEqual(emitter().emit(before), emitter().emit(after))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeReassociatedRegionTests(unittest.TestCase):
    def test_source_effects_and_failure_prefix(self):
        from functools import wraps
        from unittest.mock import patch
        from aks.ir import Tensor
        from test_bounded_regions import NativeBoundedRegionTests
        original = Tensor.sum
        @wraps(original)
        def fast_sum(tensor, axis=-1, keepdims=False, **kwargs):
            return original(tensor, axis, keepdims, order='reassociated')
        with patch.object(Tensor, 'sum', fast_sum):
            NativeBoundedRegionTests().test_source_effect_order_and_failure_prefix()

    def test_loop_tail_special_values_and_matrix(self):
        import numpy as np
        from aks import bfloat16_dtype, OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'reassociated-regions'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(241030)
        for backend in ('llvm', 'c'):
            for width, matrix, kind in ((7, False, 'softmax'), (33, False, 'nested'),
                                        (129, False, 'softmax'), (129, True, 'softmax')):
                graph = recurrence(width=width, matrix=matrix, kind=kind)
                executables = []
                for enabled in (False, True):
                    with nullcontext() if enabled else previous():
                        exe = compiler.build(graph, backend=backend, schedule=schedule(matrix))
                    directory = root / f'{backend}-{width}-{matrix}-{enabled}'
                    export_bundle(exe, directory)
                    executables.append(OperatorBundle(directory).load())
                inputs = dict(x=guarded_copy(rng.normal(0, .2, (17, width)).astype('f4')),
                              count=guarded_copy(np.array(0, 'i4')),
                              weight=guarded_copy(rng.normal(0, .02, (width, width)).astype(bfloat16_dtype())))
                arrays = {k: v.array for k, v in inputs.items()}
                outputs = [guarded_empty((17, width), 'f4') for _ in executables]
                workspaces = [guarded_empty((e.workspace_bytes,), 'u1') for e in executables]
                calls = [e.prepare(**arrays, outputs=(o.array,), workspace=w.array)
                         for e, o, w in zip(executables, outputs, workspaces)]
                for count in (0, 1, 3, 2):
                    arrays['count'][...] = count
                    arrays['x'][...] = rng.normal(0, .2, (17, width))
                    for call in calls:
                        call()
                    np.testing.assert_allclose(outputs[0].array, outputs[1].array, rtol=2e-6, atol=2e-7)
                    expected, = graph.interpret(**arrays)
                    np.testing.assert_allclose(outputs[1].array, expected, rtol=.005, atol=3e-5)
                    for value in (*inputs.values(), *outputs, *workspaces):
                        value.check()
                arrays['x'][0, 0], arrays['x'][1, 0], arrays['x'][2, 0] = np.nan, np.inf, -np.inf
                for call in calls:
                    call()
                np.testing.assert_allclose(outputs[0].array, outputs[1].array, rtol=2e-6, atol=2e-7)
                for value in (*inputs.values(), *outputs, *workspaces):
                    value.check()


if __name__ == '__main__':
    unittest.main()
