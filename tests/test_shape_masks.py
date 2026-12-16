"""Shape-only mask pruning must not remove runtime dependencies or tails."""
import unittest

import numpy as np
from aks import Kernel, arange, input_tensor
from aks.access_analysis import IndexIncrementAnalysis
from aks.sve_reference import _row_mask_parts, _shape_interval


class ShapeMasks(unittest.TestCase):
    def test_full_and_partial_static_columns(self):
        for width in (1, 15, 16, 17, 64, 65):
            col = arange(width).reshape(1, width)
            for limit in (width, width-1):
                mask = (col >= 0) & (col < limit)
                guards, rest = _row_mask_parts(mask, IndexIncrementAnalysis())
                factored = rest
                for guard in guards:
                    factored = factored & guard
                actual = Kernel('remaining', factored.broadcast_to(mask.shape)).interpret()[0]
                np.testing.assert_array_equal(actual, Kernel('original', mask).interpret()[0])
                if limit == width:
                    self.assertFalse(guards)
                    self.assertEqual(rest.op, 'constant')

    def test_row_predicate_remains_dynamic(self):
        row = input_tensor('row', (3, 1), 'i32')
        col = arange(19).reshape(1, 19)
        mask = (row >= 0) & (col >= 0) & (col < 19)
        guards, rest = _row_mask_parts(mask, IndexIncrementAnalysis())
        self.assertEqual(len(guards), 1)
        self.assertEqual(rest.op, 'constant')
        rows = np.array([[-1], [0], [2]], 'i4')
        np.testing.assert_array_equal(
            Kernel('factored', (guards[0] & rest).broadcast_to(mask.shape)).interpret(row=rows)[0],
            Kernel('original', mask).interpret(row=rows)[0])

    def test_runtime_and_potentially_failing_subtrees_not_folded(self):
        x = input_tensor('x', (19,), 'i32')
        col = arange(19)
        for mask in ((x >= 0) | (col < 19), (col // x) < 19):
            self.assertIsNone(_shape_interval(mask, {}))
            guards, rest = _row_mask_parts(mask, IndexIncrementAnalysis())
            self.assertFalse(guards)
            self.assertEqual(rest, mask)

    def test_wrapping_integer_range_does_not_prove_true(self):
        value = arange(4) + 2147483646
        mask = value >= 0
        span = _shape_interval(mask, {})
        self.assertEqual((span.low, span.high), (0, 1))
        guards, rest = _row_mask_parts(mask, IndexIncrementAnalysis())
        self.assertFalse(guards)
        self.assertEqual(rest, mask)


if __name__ == '__main__':
    unittest.main()
