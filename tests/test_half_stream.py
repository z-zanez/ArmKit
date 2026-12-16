import os
import unittest

import numpy as np

from aks import Kernel, Schedule, arange, input_tensor, jit, select
from aks.arm import lower_sve
from aks.vector_phases import walk
from test_auto_schedule import TARGET


class HalfStream(unittest.TestCase):
    def test_mask_pressure(self):
        from aks.sve_half_stream import _peel_tail
        self.assertTrue(_peel_tail(175, 192, 32, 3, 4))
        self.assertFalse(_peel_tail(175, 192, 64, 3, 4))
        self.assertFalse(_peel_tail(175, 192, 32, 9, 14))
        self.assertFalse(_peel_tail(192, 192, 32, 3, 4))
        self.assertTrue(_peel_tail(151, 158, 16, 5, 8))
        self.assertFalse(_peel_tail(181, 186, 16, 5, 8))

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'needs native compiler')
    def test_wide_fill(self):
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def prefix(x):
                i = arange(1385)
                valid = (i // 277 < 4) & (i % 277 < 175)
                return select(valid, x.reshape(1385) * 0.125 + 0.5, -1.25).reshape(5, 277)

            x = np.arange(1385, dtype='f2').reshape(5, 277)
            expected = np.full_like(x, -1.25)
            expected[:4, :175] = x[:4, :175] * 0.125 + 0.5
            with prefix:
                np.testing.assert_array_equal(prefix(x).view('u2'), expected.view('u2'))

    def test_domains(self):
        from aks.sve_half_stream import _rectangle
        i = arange(335)
        self.assertEqual(_rectangle((i // 67 + 1 < 5) & (i % 67 <= 13), 335), (67, 4, 14))
        self.assertIsNone(_rectangle((i // 5 < 4) & (i % 67 < 15), 335))
        self.assertIsNone(_rectangle(i % 67 + 2147483647 < 5, 335))

    def test_lowering(self):
        def fast(y):
            p = lower_sve(Kernel('stream', y), Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
            return any(ins.op == 'arm_store_f16' for ins in walk(p.body))
        x = input_tensor('x', (5, 67), 'f16')
        i = arange(335)
        valid = (i // 67 + 1 < 5) & (i % 67 + 1 < 67)
        y = x.reshape(335).take(select(valid, i + 68, 0)) * 0.25
        self.assertTrue(fast(select(valid, y, 0.).reshape(5, 67)))
        self.assertTrue(fast(x * 0.5 + x))
        self.assertFalse(fast(x.cast('f32').cast('f16') + x))
        self.assertFalse(fast(select(i < 123, y, 0.)))

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'needs native compiler')
    def test_values(self):
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def stream(x, y):
                i = arange(335)
                valid = (i // 67 + 1 < 5) & (i % 67 + 1 < 67)
                v = x.reshape(335).take(select(valid, i + 68, 0))
                return select(valid, v * 1.125 - y.reshape(335), -2.).reshape(5, 67)

            @jit(backend=backend)
            def dense(x, y):
                return (x * y) + x

            rng = np.random.default_rng(33)
            a, b = rng.normal(size=(2, 5, 67)).astype('f2')
            a[0, :4] = [0., -0., 2**-24, -2**-20]
            with stream, dense:
                for x in (a, a[:, ::-1]):
                    expect = np.full_like(a, -2.)
                    expect[:-1, :-1] = x[1:, 1:] * np.float16(1.125) - b[:-1, :-1]
                    np.testing.assert_array_equal(stream(x, b).view('u2'), expect.view('u2'))
                    np.testing.assert_array_equal(dense(x, b).view('u2'), (x * b + x).view('u2'))
