"""Independent-output reductions preserve ordered accumulation and live views."""

from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import DType, Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_axis_reduction import independent_reduction


TARGET = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
SCHEDULE = Schedule(matrix_engine='sve', tile=(2, 32, 1))


def exact_equal(actual, expected):
    if expected.dtype.kind == 'f' or expected.dtype.name == 'bfloat16':
        # NumPy does not recognize extension bfloat16 NaNs in assert_array_equal.
        np.testing.assert_array_equal(actual.astype('f8'), expected.astype('f8'))
        finite = np.isfinite(expected)
        word = 'u' + str(expected.dtype.itemsize)
        np.testing.assert_array_equal(actual.view(word)[finite], expected.view(word)[finite])
    else:
        np.testing.assert_array_equal(actual, expected)


@contextmanager
def previous_reductions():
    with patch('aks.sve_axis_reduction.independent_reduction', return_value=False):
        yield


def graph(shape, dtype='f32', axis=0, keepdims=False, materialized=False):
    x = input_tensor('x', shape, dtype)
    value = x.cumsum(0) if materialized else x
    return Kernel('independent_axis', tuple(getattr(value, op)(axis, keepdims, **({'order':'ordered'} if op == 'sum' else {}))
                                          for op in ('sum', 'max', 'min')))


def values(kernel):
    x = kernel.inputs[0]
    rng = np.random.default_rng(816)
    if x.dtype.floating:
        return rng.normal(size=x.shape).astype(x.dtype.numpy_name)
    return rng.integers(-2147483648, 2147483647, size=x.shape, dtype='i4').astype(x.dtype.numpy_name)


def instructions(body):
    for ins in body:
        yield ins
        yield from instructions(ins.body)


class AxisReductionTests(unittest.TestCase):
    def test_reassociated_scalar_stream_skips_workspace_for_both_layouts(self):
        from llvmlite import binding
        x, y = input_tensor('x', (1, 95)), input_tensor('y', (1, 95))
        for keep in (True, False):
            term = x * y
            graph = Kernel('stream_sum', term.sum(1, keepdims=keep, order='reassociated'))
            program = lower_sve(graph, SCHEDULE, TARGET)
            self.assertEqual(program.workspace_bytes, 0)
            ops = {i.op for i in instructions(program.body)}
            self.assertTrue({'arm_gather', 'arm_packed_load', 'arm_horizontal_tree_sum'} <= ops)
            binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
            ordered = Kernel('ordered_sum', term.sum(1, keepdims=keep, order='ordered'))
            self.assertNotIn('arm_horizontal_tree_sum', {i.op for i in instructions(
                lower_sve(ordered, SCHEDULE, TARGET).body)})

    def test_dispatch_excludes_existing_paths(self):
        for shape, dtype, axis, expected in (
                ((7, 33), 'f32', 0, False), ((7, 33), 'i32', 0, True),
                ((2, 7, 33), 'f32', 1, True), ((2, 7, 33), 'f32', 2, False),
                ((2, 7, 1), 'f32', 1, False), ((17,), 'i32', 0, False)):
            self.assertEqual(independent_reduction(graph(shape, dtype, axis).outputs[0]), expected)

    def test_both_emitters_types_axes_widths_and_empty(self):
        from llvmlite import binding
        for bits in (128, 384, 512, 2048):
            target = replace(TARGET, sve_bits=bits)
            schedule = replace(SCHEDULE, tile=(2, bits // 16, 1))
            for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
                for shape, axis in (((2, 3, 17), 0), ((2, 3, 17), 1),
                                    ((2, 3, 5, 7), 2), ((2, 0, 17), 1), ((0, 3, 17), 1)):
                    with self.subTest(bits=bits, dtype=dtype, shape=shape, axis=axis):
                        kernel = graph(shape, dtype, axis, keepdims=True)
                        with patch('aks.sve_axis_reduction.layout_guarded_reductions', return_value=None):
                            program = lower_sve(kernel, schedule, target)
                        code = VectorCEmitter().emit(program)
                        binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
                        operations = [i.op for i in instructions(program.body)]
                        self.assertFalse(any(op.startswith('arm_horizontal_') for op in operations))
                        self.assertNotIn('arm_lane_predicate', operations)
                        if np.prod(shape):
                            self.assertIn('svadd_', code)
                        for region in program.preparations:
                            self.assertEqual(dict(region.layout)['axis'], len(shape)-1)

    def test_unchanged_paths_keep_exact_sources(self):
        for shape, dtype, axis in (((7, 33), 'f32', 0), ((7, 33), 'i32', 1),
                                   ((2, 7, 33), 'f32', 2), ((2, 7, 1), 'f32', 1)):
            kernel = graph(shape, dtype, axis)
            new = lower_sve(kernel, SCHEDULE, TARGET)
            with previous_reductions():
                old = lower_sve(kernel, SCHEDULE, TARGET)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(new), emitter().emit(old))

    def test_layout_dispatch_contains_preparation_and_reuses_scratch(self):
        from llvmlite import binding
        for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
            for shape, axis in (((3, 7, 17), 0), ((3, 7, 17), 1), ((17, 35), 0)):
                kernel = graph(shape, dtype, axis)
                if not independent_reduction(kernel.outputs[0]):
                    continue
                with previous_reductions():
                    old = lower_sve(kernel, SCHEDULE, TARGET)
                program = lower_sve(kernel, SCHEDULE, TARGET)
                self.assertEqual(program.workspace_bytes, old.workspace_bytes)
                self.assertFalse(program.preparations)
                self.assertEqual([i.op for i in program.body], ['if', 'if'])
                self.assertTrue(any(i.op.startswith('arm_horizontal_') for i in instructions(program.body[0].body)))
                self.assertFalse(any(i.op.startswith('arm_horizontal_') for i in instructions(program.body[1].body)))
                self.assertTrue(all(i.op in {'stride', 'constant', 'eq', 'logical_not'} for i in program.setup))
                binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()

    def test_materialized_sources_no_longer_extract_lanes(self):
        kernel = graph((3, 7, 17), axis=1, materialized=True)
        new = lower_sve(kernel, SCHEDULE, TARGET)
        with previous_reductions():
            old = lower_sve(kernel, SCHEDULE, TARGET)
        # The generic snapshot path now vectorizes even without axis scheduling.
        self.assertTrue(any(i.op == 'arm_gather' and i.attrs.get('dynamic_workspace')
                            for i in instructions(old.body)))
        self.assertNotIn('arm_lane_predicate', [i.op for i in instructions(old.body)])
        self.assertNotIn('arm_lane_predicate', [i.op for i in instructions(new.body)])
        self.assertLessEqual(new.workspace_bytes, old.workspace_bytes)
        with patch('aks.sve_axis_reduction.layout_guarded_reductions', return_value=None):
            unguarded = lower_sve(kernel, SCHEDULE, TARGET)
        for emitter in (VectorCEmitter, VectorLLVMEmitter):
            self.assertEqual(emitter().emit(new), emitter().emit(unguarded))

    def test_unit_reduction_axis_keeps_unguarded_path(self):
        from llvmlite import binding
        for dtype in ('f32', 'i32'):
            kernel = graph((3, 1, 17), dtype, 1)
            program = lower_sve(kernel, SCHEDULE, TARGET)
            binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
            with patch('aks.sve_axis_reduction.layout_guarded_reductions', return_value=None):
                unguarded = lower_sve(kernel, SCHEDULE, TARGET)
            self.assertEqual(VectorCEmitter().emit(program), VectorCEmitter().emit(unguarded))

    def test_interpreter_matches_independent_ordered_oracle(self):
        for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
            for axis in (0, 1):
                kernel = graph((3, 7, 17), dtype, axis)
                array = values(kernel)
                floating = DType(dtype).floating
                accumulation = np.zeros(kernel.outputs[0].shape, dtype='f4' if floating else 'i4')
                for index in range(array.shape[axis]):
                    accumulation = np.add(accumulation, np.take(array, index, axis).astype(accumulation.dtype),
                                          dtype=accumulation.dtype)
                expected = (accumulation, array.max(axis), array.min(axis))
                for actual, wanted in zip(kernel.interpret(x=array), expected):
                    np.testing.assert_array_equal(actual, wanted)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled SVE execution')
class NativeAxisReductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.compiler = Compiler()
        cls.schedule = replace(SCHEDULE, tile=(2, Target.host().sve_bits // 16, 1))

    def check(self, kernel, array, *, deploy=False):
        from aks import OperatorBundle, export_bundle
        for backend in ('c', 'llvm'):
            exe = self.compiler.build(kernel, backend=backend, schedule=self.schedule)
            scratch = np.full(exe.workspace_bytes + 128, 165, 'u1')
            guards = [np.full(int(np.prod(n.shape)) + 32, 93, dtype=n.dtype.numpy_name) for n in kernel.outputs]
            outputs = tuple(g[16:-16].reshape(n.shape) for n, g in zip(kernel.outputs, guards))
            call = exe.native(self.compiler).prepare(x=array, outputs=outputs, workspace=scratch[64:-64])
            for _ in range(2):
                with np.errstate(invalid='ignore', over='ignore'):
                    expected = kernel.interpret(x=array)
                    call()
                for actual, wanted in zip(outputs, expected):
                    exact_equal(actual, wanted)
                for guard in guards:
                    np.testing.assert_array_equal(guard[:16], 93)
                    np.testing.assert_array_equal(guard[-16:], 93)
                np.testing.assert_array_equal(scratch[:64], 165)
                np.testing.assert_array_equal(scratch[-64:], 165)
                array[...] = np.flip(array, axis=0).copy()
            if deploy:
                directory = Path(os.environ['AKS_TEST_ARTIFACTS']) / ('axis-reduction-' + backend)
                export_bundle(exe, directory)
                with patch.object(type(self.compiler), '_build_artifact', side_effect=AssertionError('reload compiled')):
                    loaded = OperatorBundle(directory).load()
                    for actual, wanted in zip(loaded(x=array), kernel.interpret(x=array)):
                        exact_equal(actual, wanted)

    def test_types_axes_keepdims_and_views(self):
        for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
            for axis in (0, 1):
                kernel = graph((3, 7, 17), dtype, axis, keepdims=axis == 0)
                array = values(kernel)
                self.check(kernel, array)
                self.check(kernel, np.asfortranarray(array)[::-1, :, ::-1])

    def test_same_executable_rebinds_both_reduction_directions(self):
        for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
            kernel = graph((3, 7, 17), dtype, 1)
            array = values(kernel)
            direct = np.moveaxis(np.ascontiguousarray(np.moveaxis(array, 1, -1)), -1, 1)
            for backend in ('c', 'llvm'):
                exe = self.compiler.build(kernel, backend=backend, schedule=self.schedule)
                for view in (array, direct, array[..., ::-1], direct[:, ::-1], array):
                    for actual, wanted in zip(exe(x=view), kernel.interpret(x=view)):
                        exact_equal(actual, wanted)

    def test_empty_and_four_dimensional(self):
        for shape, axis in (((2, 0, 17), 1), ((0, 3, 17), 1), ((2, 3, 0), 0),
                            ((3, 1, 17), 1), ((2, 3, 5, 7), 2)):
            for dtype in ('f32', 'i32'):
                kernel = graph(shape, dtype, axis, keepdims=True)
                self.check(kernel, values(kernel))

    def test_order_nan_signed_zero_overflow_and_deployment(self):
        kernel = graph((3, 7, 17), axis=1)
        array = np.zeros((3, 7, 17), 'f4')
        array[:, :3, 0] = [2**24, 1, -(2**24)]
        array[:, :, 1] = -0.
        array[:, 0, 2] = np.nan
        array[:, :2, 3] = [np.inf, -np.inf]
        array[:, :2, 4] = [-0., 0.]
        self.check(kernel, array, deploy=True)
        kernel = graph((17, 35), 'i32', 0)
        self.check(kernel, np.full((17, 35), 2147483647, 'i4'))

    def test_materialized_source_and_fused_consumers(self):
        kernel = graph((3, 7, 17), axis=1, materialized=True)
        self.check(kernel, values(kernel))
        x = input_tensor('x', (3, 7, 17))
        center = x - x.sum(1, True, order='ordered') / 7
        normalized = center / ((center * center).sum(1, True, order='ordered') / 7 + .01).sqrt()
        kernel = Kernel('axis_normalization', normalized)
        self.check(kernel, values(kernel))


if __name__ == '__main__':
    unittest.main()
