import os
import unittest

import numpy as np

from aks import Kernel, Schedule, arange, input_tensor, jit, select
from aks.arm import lower_sve
from aks.vector_phases import walk
from test_auto_schedule import TARGET


def field(x, width):
    r = arange(7).reshape(7, 1) * 2 - 1
    c = arange(19).reshape(1, 19) * 3 + 1
    mask = (r >= 0) & (c < 49)
    ids = select(mask, r * 49 + c, 0).reshape(133)
    values = x.reshape(3, 588).take(ids, axis=1)
    return select(mask.reshape(1, 133), values, -3.5).reshape(3, 133 // width, width)


class RowSpanTests(unittest.TestCase):
    def test_interleaved_range(self):
        def loads(width, step, offset):
            x = input_tensor('x', (3, 5, width))
            rows = arange(5).reshape(5, 1) * width
            cols = arange(17).reshape(1, 17) * step + offset
            idx = (rows + cols).reshape(85)
            y = x.reshape(3, 5 * width).take(idx, axis=1).reshape(3, 5, 17)
            p = lower_sve(Kernel('stream', y), Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
            return [i.attrs['field'] for i in walk(p.body) if i.op == 'arm_load_field']
        self.assertIn(0, loads(34, 2, 0))
        self.assertIn(1, loads(34, 2, 1))
        self.assertFalse(loads(33, 2, 0))
        self.assertFalse(loads(51, 3, 1))

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_interleaved_views(self):
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def difference(x):
                row = arange(5).reshape(5, 1) * 34
                col = arange(17).reshape(1, 17) * 2
                flat = x.reshape(3, 170)
                even = flat.take((row + col).reshape(85), axis=1)
                odd = flat.take((row + col + 1).reshape(85), axis=1)
                return (even - odd).reshape(3, 5, 17)

            with difference:
                for dtype in ('f4', 'i4'):
                    x = np.arange(510, dtype=dtype).reshape(3, 5, 34) ** 2
                    for data in (x, x[:, :, ::-1], x[:, ::-1, :]):
                        np.testing.assert_array_equal(difference(data), data[:, :, ::2] - data[:, :, 1::2])

    def test_predicate_preserves_row_width(self):
        def ops(width):
            y = field(input_tensor('x', (3, 588)), width)
            p = lower_sve(Kernel('field', y), Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
            return [i.op for i in walk(p.body)]
        self.assertNotIn('arm_lane_predicate', ops(19))
        self.assertIn('arm_lane_predicate', ops(7))

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_broadcast_indices(self):
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def lookup(x):
                r = arange(7).reshape(7, 1) * 2 - 1
                c = arange(19).reshape(1, 19) * 3 + 1
                mask = (r >= 0) & (c < 49)
                ids = select(mask, r * 49 + c, 0).reshape(133)
                values = x.reshape(3, 588).take(ids, axis=1)
                return select(mask.reshape(1, 133), values, -3.5).reshape(3, 7, 19)

            x = np.arange(3 * 588, dtype='f4').reshape(3, 12, 49)
            with lookup:
                for data in (x, x[:, :, ::-1]):
                    expected = np.full((3, 7, 19), -3.5, dtype='f4')
                    expected[:, 1:, :16] = data[:, 1::2, 1::3]
                    np.testing.assert_array_equal(lookup(data), expected)
