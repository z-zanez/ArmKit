"""Sparse lane packing must preserve positions, values, and masked stores."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor, select


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativePowerCompactionTests(unittest.TestCase):
    def test_all_masks_and_tail(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        target = Target.host()
        lanes = target.sve_bits // 32
        rng = np.random.default_rng(8731)
        if lanes <= 16:
            masks = ((np.arange(1 << lanes, dtype='u4')[:, None]
                      >> np.arange(lanes, dtype='u4')) & 1).ravel()
        else:
            masks = rng.integers(0, 2, size=4096 * lanes, dtype='u4')
        size = len(masks) + 3
        arrays = dict(x=np.exp2(rng.uniform(-149, 127, size)).astype('f4')[::-1],
                      y=rng.uniform(-4, 4, size).astype('f4')[::-1],
                      mask=np.concatenate((masks, [1, 0, 1])).astype('f4'))
        special = np.array([0., -0., -2., -1., .5, 1., 2., np.inf,
                            -np.inf, np.nan, np.nextafter(np.float32(0), np.float32(1))], 'f4')
        arrays['x'][::97] = np.resize(special, len(arrays['x'][::97]))
        arrays['y'][::131] = np.resize(special, len(arrays['y'][::131]))
        with np.errstate(all='ignore'):
            reference = np.power(arrays['x'].astype('f8'), arrays['y'].astype('f8')).astype('f4')
        expected = np.where(arrays['mask'] > 0, reference, np.float32(-17))
        x, y, mask = (input_tensor(name, (size,)) for name in ('x', 'y', 'mask'))
        kernel = Kernel('compact_power', select(mask > 0, x ** y, -17.))
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'compaction')
        for backend in ('c', 'llvm'):
            schedule = replace(Schedule(**compiler.plan(kernel, backend=backend, target=target)['schedule']),
                               output_layout='strided')
            exe = compiler.build(kernel, backend=backend, schedule=schedule, target=target)
            output = guarded_empty((size * 2,), 'f4')
            output.array.fill(-12345.)
            scratch = guarded_empty((exe.workspace_bytes,), 'u1')
            call = exe.prepare(**arrays, outputs=(output.array[::2],), workspace=scratch.array)
            for _ in range(2):
                actual = call()[0]
                np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
                np.testing.assert_array_equal(np.isinf(actual), np.isinf(expected))
                known = ~np.isnan(expected)
                np.testing.assert_array_equal(np.signbit(actual[known]), np.signbit(expected[known]))
                finite = np.isfinite(expected)
                ulps = np.abs(actual[finite].view('u4').astype('i8') - expected[finite].view('u4').astype('i8'))
                self.assertLessEqual(int(ulps.max(initial=0)), 4, backend)
                np.testing.assert_array_equal(output.array[1::2], np.float32(-12345))
                output.check()
                scratch.check()
            print('POWER_COMPACTION_MASKS_PASS', backend, lanes, len(masks) // lanes, flush=True)
