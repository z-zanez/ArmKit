import os
import unittest

import numpy as np

from aks import bfloat16_dtype, jit


def accumulate(series, seed):
    state = seed
    for t in range(series.shape[0]):
        state = state * .5 + series[t].cast('f32')
    return state


def reverse_accumulate(series, seed):
    state = seed
    for t in range(series.shape[0]):
        state = state * .5 + series[series.shape[0] - 1 - t].cast('f32')
    return state


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeStreamedLoopInputs(unittest.TestCase):
    def test_order_and_strided_replay(self):
        for backend in ('c', 'llvm'):
            for program, reverse in ((accumulate, False), (reverse_accumulate, True)):
                with self.subTest(backend=backend, reverse=reverse), jit(program, backend=backend) as fn:
                    for dtype in (np.float32, np.float16, bfloat16_dtype()):
                        raw = np.arange(7 * 66, dtype='f4').reshape(7, 66).astype(dtype)
                        for view in (raw[::-1, 1::2], raw[:, -2::-2], np.broadcast_to(raw[:1, :33], (7, 33))):
                            seed = np.linspace(0, 1, view.shape[1], dtype='f4')
                            keep = view.copy()
                            output = np.empty_like(seed)
                            with fn.prepare(view, seed, outputs=output) as call:
                                for first in (1., -3.):
                                    seed[0] = first
                                    expected = seed.copy()
                                    for row in view[::-1] if reverse else view:
                                        expected = expected * .5 + row.astype('f4')
                                    call()
                                    np.testing.assert_array_equal(output, expected)
                            np.testing.assert_array_equal(view, keep)
