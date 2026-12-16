"""Index-value facts agree with independent finite differences, including wrap."""
import unittest

import numpy as np

from aks import Kernel, arange, input_tensor, select
from aks.access_analysis import IndexIncrementAnalysis


class IndexIncrementTests(unittest.TestCase):
    def check_increment(self, node, axis, expected, **inputs):
        analysis = IndexIncrementAnalysis()
        self.assertEqual(analysis.increment(node, axis), expected)
        self.assertEqual(analysis.increment(node, axis), expected)
        if expected is not None:
            with np.errstate(over='ignore'):
                values = Kernel('index_values', node).interpret(**inputs)[0]
            differences = np.diff(values.astype('i8'), axis=axis)
            modular = (differences + 2**31) % 2**32 - 2**31
            np.testing.assert_array_equal(modular, np.full(modular.shape, expected, 'i8'))

    def test_broadcast_block_coordinates_and_runtime_origins(self):
        row = input_tensor('row', (), 'i32')
        column = input_tensor('column', (), 'i32')
        index = (row + arange(3).reshape(3, 1)) * 53 + column + arange(19).reshape(1, 19)
        for origin in (-2147483648, -3, 0, 2147483647):
            inputs = dict(row=np.array(origin, 'i4'), column=np.array(origin, 'i4'))
            self.check_increment(index, 0, 53, **inputs)
            self.check_increment(index, 1, 1, **inputs)

    def test_transpose_slice_and_reshape(self):
        value = arange(120).reshape(3, 5, 8)
        for node, axis, expected in ((value, 0, 40), (value, 1, 8), (value, 2, 1),
            (value.transpose(2, 0, 1), 0, 1), (value[:, ::-1, ::2], 1, -8),
            (value[:, ::-1, ::2], 2, 2), (value.reshape(10, 12), 1, 1),
            (arange(6).reshape(2, 3, 1).reshape(3, 2), 1, 1)):
            self.check_increment(node, axis, expected)

    def test_unknown_data_is_not_sampled_or_confused_with_address_stride(self):
        matrix = input_tensor('matrix', (3, 19), 'i32')
        rows = input_tensor('rows', (3, 1), 'i32')
        self.check_increment(matrix, 1, None)
        self.check_increment(rows.broadcast_to(3, 19), 1, 0, rows=np.arange(3, dtype='i4').reshape(3, 1))
        self.check_increment(rows.broadcast_to(3, 19).reshape(19, 3), 1, None)
        self.check_increment(matrix + arange(19), 1, None)

    def test_constants_modular_steps_and_conditional_invariance(self):
        index = arange(19)
        condition = input_tensor('condition', (), 'bool')
        self.check_increment((index * 2147483647) * 2 + index * 3, 0, 1)
        self.check_increment(select(condition, index + 4, index - 8), 0, 1,
                             condition=np.array(False))
        self.check_increment(select(index < 4, index + 4, index - 8), 0, None)
        self.check_increment(index % 3, 0, None)
        self.check_increment(index.cast('i8').cast('i32'), 0, None)

    def test_bounded_analysis_does_not_recurse_through_deep_graph(self):
        value = arange(19)
        for _ in range(300):
            value = value + 1
        self.assertIsNone(IndexIncrementAnalysis().increment(value, 0))

    def test_symbolic_dimensions_need_specialization(self):
        value = input_tensor('value', ('M', 'N'), 'i32')
        self.assertIsNone(IndexIncrementAnalysis().increment(value, 1))
        concrete_result = input_tensor('value', ('M', 19), 'i32')[0]
        self.assertEqual(concrete_result.shape, (19,))
        self.assertIsNone(IndexIncrementAnalysis().increment(concrete_result, 0))

    def test_unique_chunks_follow_modular_period_not_nonzero_step(self):
        analysis = IndexIncrementAnalysis()
        origin = input_tensor('origin', (), 'i32')
        for step in (-2147483648, -1073741824, -65536, -3, -2, -1, 0, 1, 2, 3,
                     65536, 268435456, 536870912, 1073741824, 2147483647):
            node = origin + arange(67) * step
            for lanes in (1, 2, 3, 4, 8, 16, 32, 64, 67):
                offsets = [(2147483647 + lane * step) % (1 << 32) for lane in range(lanes)]
                self.assertEqual(analysis.unique_lanes(node, 0, lanes), len(set(offsets)) == lanes)
        self.assertFalse(analysis.unique_lanes(input_tensor('unknown', (16,), 'i32'), 0, 16))
        self.assertFalse(analysis.unique_lanes(arange(16).cast('f32'), 0, 16))
        for lanes in (0, -1, True, 1.5):
            with self.assertRaises(ValueError): analysis.unique_lanes(arange(16), 0, lanes)

    def test_runtime_uniform_coefficients_and_conservative_boundaries(self):
        analysis = IndexIncrementAnalysis()
        stride = input_tensor('stride', (3, 1), 'i32')
        condition = input_tensor('condition', (3, 1), 'bool')
        index = arange(38).reshape(1, 38)
        source = stride * index + 7
        candidates = (source, source[:, ::-2], source.T, source.reshape(6, 19),
                      select(condition, source, index * (stride + 1)))
        data = np.array([[0], [3], [-2147483648]], 'i4')
        for value in candidates:
            axis = 0 if value is candidates[2] else len(value.shape) - 1
            self.assertTrue(analysis.has_uniform_increment(value, axis))
            self.assertIsNone(analysis.increment(value, axis))
            inputs = dict(stride=data)
            if value is candidates[-1]: inputs['condition'] = np.array([[True], [False], [True]])
            with np.errstate(over='ignore'):
                actual = Kernel('uniform', value).interpret(**inputs)[0].astype('i8')
            differences = (np.diff(actual, axis=axis) + 2**31) % 2**32 - 2**31
            np.testing.assert_array_equal(differences, np.broadcast_to(np.take(differences, [0], axis=axis), differences.shape))
        unknown = input_tensor('unknown', (3, 38), 'i32')
        for value in (unknown, source * source, source % 3, source // 2,
                      source.cast('i8').cast('i32'), select(index < 7, source, index),
                      source.reshape(2, 57)):
            self.assertFalse(analysis.has_uniform_increment(value, len(value.shape) - 1))
        deep = source
        for _ in range(300): deep = deep + 1
        self.assertFalse(analysis.has_uniform_increment(deep, 1))


if __name__ == '__main__':
    unittest.main()
