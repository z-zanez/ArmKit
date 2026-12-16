"""Checked row access and final-axis-vectorized reductions via the public JIT."""
import os
import unittest
from types import SimpleNamespace

import numpy as np

from aks import Kernel, KernelAssertionError, bfloat16_dtype, input_tensor, jit


def interpolate(vertices, neighbors, barycentric):
    values = vertices.take(neighbors, axis=0).cast('f32')
    return (values * barycentric.reshape(neighbors.shape[0], neighbors.shape[1], 1)).sum(1)


def greatest_feature(batches, neighbors):
    return batches.take(neighbors, axis=1).max(2)


class CheckedTakeProofTests(unittest.TestCase):
    def test_proof_matches_exact_source_indices_and_axis(self):
        from aks.sve_take import proven_take
        from aks.segmented import primitive
        x = input_tensor('x', (4, 4, 17), 'f32')
        a = input_tensor('a', (3,), 'i32')
        b = input_tensor('b', (3,), 'i32')
        checked = x.take(a, axis=0)
        token, value = checked.args
        driver = SimpleNamespace(kernel=Kernel('rows', checked), materialized={})
        self.assertTrue(proven_take(driver, token, value))
        self.assertFalse(proven_take(driver, token, primitive('take', x, b, 0)))
        self.assertFalse(proven_take(driver, token, primitive('take', x, a, 1)))
        other = input_tensor('other', x.shape, 'f32')
        self.assertFalse(proven_take(driver, token, primitive('take', other, a, 0)))
        driver.materialized[a] = (0, 'i32')
        self.assertFalse(proven_take(driver, token, value))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeRoutedReductions(unittest.TestCase):
    def test_terminal_sum_needs_no_private_output_copy(self):
        vertices = np.arange(7 * 31, dtype='f4').reshape(7, 31)
        neighbors = np.array([[3, 2], [6, 1]], dtype='i4')
        weights = np.array([[.25, .75], [.5, .5]], dtype='f4')
        for backend in ('c', 'llvm'):
            with self.subTest(backend=backend), jit(interpolate, backend=backend) as fn:
                executable = fn.compile(vertices, neighbors, weights)
                self.assertEqual(executable.workspace_bytes, 0)
                expected = (vertices[neighbors] * weights[:, :, None]).sum(1)
                np.testing.assert_array_equal(executable(vertices, neighbors, weights), expected)

    def test_interpolation_views_and_checked_replay(self):
        # Mesh elements share vertices. Repeated indices and a partial last vector
        # exercise the same code as expert routing without its permutation assumption.
        neighbors = np.array([[2, 1, 2], [0, 4, 3]], dtype='i4')
        weights = np.array([[.25, .5, .25], [.5, .125, .375]], dtype='f4')
        for backend in ('c', 'llvm'):
            for dtype in (np.float32, np.float16, bfloat16_dtype(), np.int32):
                with self.subTest(backend=backend, dtype=dtype), jit(interpolate, backend=backend) as fn:
                    base = (np.arange(190).reshape(5, 38) % 23).astype(dtype)
                    for vertices in (base[::-1, ::-2], np.broadcast_to(base[:, :1], (5, 19))):
                        expected = (vertices.astype('f4')[neighbors] * weights[:, :, None]).sum(1)
                        guard = np.full(expected.size + 2, -91, dtype='f4')
                        out = guard[1:-1].reshape(expected.shape)
                        with fn.prepare(vertices, neighbors, weights, outputs=out) as call:
                            call()
                            np.testing.assert_array_equal(out, expected)
                            np.testing.assert_array_equal(guard[[0, -1]], [-91, -91])
                            original = neighbors[-1, -1]
                            for bad in (-1, len(vertices)):
                                neighbors[-1, -1] = bad
                                guard.fill(-91)
                                try:
                                    with self.assertRaises(KernelAssertionError):
                                        call()
                                    np.testing.assert_array_equal(guard, -91)
                                finally:
                                    neighbors[-1, -1] = original

    def test_nonleading_axis_and_integer_extrema(self):
        x = np.arange(2 * 8 * 19, dtype='i4').reshape(2, 8, 19)[:, ::-1, ::-1]
        ids = np.array([[1, 3], [5, 0], [1, 1]], dtype='i4')
        expected = x[:, ids, :].max(2)
        for backend in ('c', 'llvm'):
            with self.subTest(backend=backend), jit(greatest_feature, backend=backend) as fn:
                np.testing.assert_array_equal(fn(x, ids), expected)
