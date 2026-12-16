"""Strided metadata views agree with actual NumPy indexing without allocation."""

import itertools
import unittest

import numpy as np

from aks.tensor_metadata import _TensorView


class TensorMetadataTests(unittest.TestCase):
    def test_indexing_strides_offsets_and_bounds(self):
        parent = np.arange(4*5*6, dtype='f4').reshape(4, 5, 6)
        for array in (parent, parent[::-1, ::-2, ::2], parent.transpose(2, 0, 1),
                      np.broadcast_to(parent[:1, :1, :], (4, 5, 6))):
            view = _TensorView('input', array.shape, array.strides, array.itemsize)
            for keys in itertools.product((slice(None), slice(None, None, -1), slice(1, 3), 0), repeat=3):
                if all(type(k) is int for k in keys): continue
                for indices in (keys, (None, *keys), (*keys[:1], None, *keys[1:])):
                    actual, expected = view[indices], array[indices]
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertEqual(actual.strides, expected.strides)
                    if not expected.size: continue
                    offset = expected.ctypes.data-array.ctypes.data
                    self.assertEqual(actual.offset, offset)
                    addresses = [offset+sum(i*s for i, s in zip(index, expected.strides))
                                 for index in np.ndindex(expected.shape)]
                    self.assertEqual(actual.bounds(), (min(addresses), max(addresses)+array.itemsize))

    def test_broadcast_sweep_and_large_shape_without_storage(self):
        view = _TensorView.contiguous('input', (1, 5, 3), 4).broadcast_to((2, 4, 5, 3))
        self.assertEqual(view.strides, (0, 0, 12, 4))
        self.assertEqual(view[0, 0, :2].bounds((0, -4, 12), {1: (-2, 3), 2: (0, 4)}), (-12, 80))
        huge = _TensorView.contiguous('symbolic', (10**12, 7), 4)
        self.assertEqual(huge[-1:, :].bounds(), ((10**12-1)*28, 10**12*28))
        self.assertEqual(huge[:0].bounds(), (0, 0))

    def test_invalid_views_and_indexing(self):
        for args in (('', (), (), 4), ('a', (2,), (), 4), ('a', (True,), (4,), 4),
                     ('a', (2,), (4,), 0), ('a', (2,), (4,), 4, True)):
            with self.assertRaises(ValueError): _TensorView(*args)
        view = _TensorView.contiguous('a', (2, 3), 4)
        for key, exception in ((2, IndexError), ((0, 0, 0), IndexError), (True, TypeError),
                               (Ellipsis, TypeError), (slice(None, None, 0), ValueError)):
            with self.assertRaises(exception): view[key]
        for shape in ((3,), (2, 4), (True, 2, 3)):
            with self.assertRaises(ValueError): view.broadcast_to(shape)


if __name__ == '__main__': unittest.main()
