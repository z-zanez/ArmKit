import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import jit
from aks.runtime import Compiler


def window_projection(x, weights):
    samples = x.window(2, 3, stride=2, dilation=2, padding=(2, 1))
    b, h, w, taps = samples.shape
    return samples.reshape(b, h*w, taps) @ weights


class WindowProjectionTests(unittest.TestCase):
    def test_reshaped_window_reads_vector_runs_with_padding_and_strides(self):
        from aks import Kernel, Schedule, input_tensor
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET
        x = input_tensor('x', (3, 53), 'i8')
        view = x.cast('f32').window(1, 5, stride=2, dilation=3, padding=(2, 1)).transpose(2, 0, 1)
        for shape in ((5, -1), (15, -1, 1)):
            program = lower_sve(Kernel('copy_window', view.reshape(*shape)),
                                Schedule(matrix_engine='sve', tile=(1, 16, 1), output_layout='strided'), TARGET)
            instructions = list(walk(program.body))
            self.assertTrue(any(i.op == 'arm_gather' and i.attrs.get('input_offset')
                                for i in instructions))
            self.assertFalse(any(i.op == 'reduce' for i in instructions))
            self.assertEqual(program.workspace_bytes, 0)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                emitter().emit(program)

    def test_single_column_contracts_the_view_directly(self):
        from aks import Kernel, input_tensor
        from aks.arm import lower_sve
        from aks.compiler_pipeline import plan_source
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET, offline_compiler
        x = input_tensor('x', (1, 3, 41))
        weights = input_tensor('weights', (2, 3, 1))
        graph = Kernel('project', window_projection(x, weights))
        for backend in ('c', 'llvm'):
            schedule, composition = plan_source(graph, offline_compiler(), TARGET, backend, None,
                                                allow_host_queries=False)
            self.assertIsNone(composition)
            program = lower_sve(graph, schedule, TARGET)
            instructions = list(walk(program.body))
            self.assertTrue(any(i.op == 'arm_gather' and i.attrs.get('input_offset') for i in instructions))
            self.assertTrue(any(i.op == 'arm_fma' for i in instructions))
            self.assertFalse(any(i.op == 'reduce' and i.attrs['extent'] == TARGET.sve_bits // 32
                                 for i in instructions))

    def test_dense_product_keeps_its_existing_plan(self):
        from aks import input_tensor
        from aks.sve_matmul import expanded_row_axis
        a = input_tensor('a', (2, 3, 4, 7))
        b = input_tensor('b', (2, 7, 1))
        self.assertIsNone(expanded_row_axis(a.reshape(2, 12, 7) @ b))
        wide = input_tensor('weights', (2, 3, 4))
        self.assertIsNone(expanded_row_axis(window_projection(a.reshape(2, 3, 28), wide)))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker required')
    def test_broadcast_batches_adjusted_strides_and_tail(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'window_projection')
        base = np.arange(123, dtype='f4').reshape(1, 3, 41) - 35
        w = np.arange(6, dtype='f4').reshape(2, 3, 1)[:, ::-1]
        for backend in ('c', 'llvm'):
            with jit(window_projection, compiler=compiler, backend=backend) as fn:
                for x in (base, base[:, ::-1, ::-1], np.broadcast_to(base[:, :, :1], base.shape)):
                    padded = np.pad(x, ((0, 0), (0, 0), (2, 1)))
                    v = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=2)[:, :, ::2, ::2]
                    expected = v.reshape(1, -1, 3) @ w
                    np.testing.assert_array_equal(fn(x, w), expected)


def windows(value, size=1, stride=1, dilation=1, left=0, right=0):
    return (value * .5 + 1).window(-1, size, stride=stride, dilation=dilation, padding=(left, right))


def columns(value):
    return value.transpose(1, 0).window(0, 3, padding=(2, 4))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeWindowTests(unittest.TestCase):
    def test_source_windows(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'windows')
        for backend in ('c', 'llvm'):
            for length in (0, 1, 7, 17, 37):
                source = (np.arange(3 * length, dtype='f4').reshape(3, length) - 20)[:, ::-1]
                for size, stride, dilation, left, right in ((1, 1, 1, 0, 19), (3, 1, 1, 4, 5),
                        (5, 2, 1, 8, 11), (3, 1, 2, 4, 7), (3, 2, 2, 4, 7)):
                    with self.subTest(backend=backend, length=length, size=size, stride=stride,
                                      dilation=dilation, left=left):
                        data = source * .5 + 1
                        padded = np.pad(data, ((0, 0), (left, right)))
                        count = max(0, (length + left + right - dilation * (size - 1) - 1) // stride + 1)
                        expected = np.stack([padded[:, position * stride + np.arange(size) * dilation]
                                             for position in range(count)], axis=1)
                        with jit(windows, backend=backend, compiler=compiler) as wrapper:
                            actual = wrapper(source, size, stride, dilation, left, right)
                            np.testing.assert_array_equal(actual, expected)

    def test_transposed_windows(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'columns')
        source = np.arange(3 * 17, dtype='f4').reshape(3, 17)[:, ::-1]
        padded = np.pad(source.T, ((2, 4), (0, 0)))
        expected = np.stack([padded[position:position + 3].T for position in range(21)])
        for backend in ('c', 'llvm'):
            with jit(columns, backend=backend, compiler=compiler) as wrapper:
                np.testing.assert_array_equal(wrapper(source), expected)




def row_taps(x, size, stride, dilation, left, right):
    return (x + 1.).window(0, size, stride=stride, dilation=dilation,
                           padding=(left, right)).transpose(0, 2, 1)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class OrthogonalWindowTests(unittest.TestCase):
    def test_row_padding_masks_after_expression_and_preserves_tail(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'row_taps')
        for backend in ('llvm', 'c'):
            with jit(row_taps, backend=backend, compiler=compiler) as function:
                for height, width, stride, dilation, left, right in (
                    (0, 17, 1, 2, 4, 4), (1, 33, 2, 2, 5, 7),
                    (5, 19, 1, 1, 0, 0), (9, 31, 2, 2, 3, 8)):
                    x = np.arange(height * width, dtype='f4').reshape(height, width)[:, ::-1]
                    if height:
                        x[0, 0] = np.nan
                    padded = np.pad(x + 1., ((left, right), (0, 0)))
                    expected = np.lib.stride_tricks.sliding_window_view(
                        padded, 2 * dilation + 1, axis=0)[::stride, :, ::dilation].transpose(0, 2, 1)
                    actual = function(x, 3, stride, dilation, left, right)
                    np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()
