import os
import unittest

import numpy as np

from aks import jit


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker required')
class StripeContract(unittest.TestCase):
    def test_widened_row_windows(self):
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def project(x, w):
                view = x.cast('f32').window(1, 4, padding=(1, 2)).window(2, 5, stride=2, padding=(2, 2))
                return view.reshape(2, -1, 20) @ w.cast('f32')

            with project:
                w = (np.arange(40) - 20).astype('i1').reshape(2, 20, 1)
                for h, width in ((5, 6), (12, 37), (12, 38)):
                    raw = (np.arange(2*h*width) * 71 % 256).astype('u1').reshape(2, h, width)
                    for src in (raw, raw.view('i1'), raw[:, :, ::-1].view('i1')):
                        padded = np.pad(src.astype('f4'), ((0, 0), (1, 2), (2, 2)))
                        view = np.lib.stride_tricks.sliding_window_view(padded, (4, 5), axis=(1, 2))
                        expected = view[:, :, ::2].reshape(2, -1, 20) @ w.astype('f4')
                        np.testing.assert_array_equal(project(src, w), expected)

    def test_short_runs_with_dilation_and_padding(self):
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def project(x, w):
                view = x.window(1, 4, stride=2, dilation=2, padding=(3, 3)).window(2, 5, padding=(2, 2))
                return view.reshape(1, -1, 20) @ w

            with project:
                w = np.arange(20, dtype='f4').reshape(1, 20, 1) - 6
                for h in (5, 9, 13):
                    x = np.arange(2*h*3, dtype='f4').reshape(2, h, 3) % 13
                    for src in (x, x[:, ::-1], x[:, :, ::-1]):
                        padded = np.pad(src, ((0, 0), (3, 3), (2, 2)))
                        view = np.lib.stride_tricks.sliding_window_view(padded, (7, 5), axis=(1, 2))
                        expected = view[:, ::2, :, ::2, :].reshape(1, -1, 20) @ w
                        np.testing.assert_array_equal(project(src, w), expected)

    def test_singleton_suffix_across_batches(self):
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def project(x, w):
                view = x.window(2, 4, stride=2, padding=(1, 1)).window(3, 5, padding=(2, 2))
                return view.transpose(0, 2, 3, 1, 4, 5).reshape(1, -1, 20) @ w

            with project:
                w = np.arange(20, dtype='f4').reshape(1, 20, 1)
                for h in (8, 10, 12):
                    x = np.arange(2*h*17, dtype='f4').reshape(2, 1, h, 17) % 31
                    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (2, 2)))
                    view = np.lib.stride_tricks.sliding_window_view(padded, (4, 5), axis=(2, 3))
                    np.testing.assert_array_equal(project(x, w), view[:, :, ::2].reshape(1, -1, 20) @ w)

    def test_long_suffix(self):
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def project(x, w):
                view = x.window(1, 4, padding=(1, 2)).window(2, 5, stride=2, padding=(2, 1))
                return view.reshape(2, -1, 20) @ w

            with project:
                src = np.arange(2*9*38, dtype='f4').reshape(2, 9, 38) % 17
                w = np.arange(40, dtype='f4').reshape(2, 20, 1)[:, ::-1]
                for x in (src, src[:, ::-1], src[:, :, ::-1], src[:, :, 1:]):
                    padded = np.pad(x, ((0, 0), (1, 2), (2, 1)))
                    view = np.lib.stride_tricks.sliding_window_view(padded, (4, 5), axis=(1, 2))
                    expected = view[:, :, ::2].reshape(2, -1, 20) @ w
                    np.testing.assert_array_equal(project(x, w), expected)

    def test_multi_axis_views(self):
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def project(x, w):
                view = x.window(1, 2, padding=(1, 0)).window(2, 4, stride=2, padding=(2, 1))
                weights = w.reshape(2, 1, 4, 2).transpose(0, 3, 2, 1).reshape(2, 8, 1)
                return view.reshape(2, -1, 8) @ weights

            with project:
                src = np.arange(2*9*37, dtype='f4').reshape(2, 9, 37)
                w = np.arange(16, dtype='f4').reshape(2, 8, 1)[:, ::-1]
                for x in (src, src[:, ::-1], src[:, :, ::-1], src[:, :, 1:]):
                    padded = np.pad(x, ((0, 0), (1, 0), (2, 1)))
                    view = np.lib.stride_tricks.sliding_window_view(padded, (2, 4), axis=(1, 2))
                    expected = view[:, :, ::2].reshape(2, -1, 8) @ w.reshape(2, 4, 2).transpose(0, 2, 1).reshape(2, 8, 1)
                    np.testing.assert_array_equal(project(x, w), expected)
