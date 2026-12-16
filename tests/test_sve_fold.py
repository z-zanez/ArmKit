import os
from pathlib import Path
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, jit
from aks.arm import lower_sve
from aks.runtime import Compiler


def fold_rows(patches, height, stride, dilation, padding):
    return patches.fold(1, height, stride=stride, dilation=dilation, padding=padding)


def weighted_fold(patches, weight, height):
    return (patches * weight + .125).fold(1, height, stride=2, dilation=2, padding=(3, 1))


def accumulate(patches, height, stride, dilation, left):
    batch, positions, channels, taps = patches.shape
    result = np.zeros((batch, height, channels), dtype=np.float32)
    for tap in range(taps):
        for position in range(positions):
            row = position * stride + tap * dilation - left
            if 0 <= row < height:
                result[:, row, :] += patches[:, position, :, tap]
    return result


class FoldLoweringTests(unittest.TestCase):
    def test_read_once_vectors_have_no_pack_workspace(self):
        patches = input_tensor('p', (33, 37, 5))
        result = (patches * .75).fold(0, 33, padding=2)
        program = lower_sve(Kernel('ordered_fold', result),
                            Schedule(matrix_engine='sve', tile=(1, 32, 1)),
                            Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))
        operations = set()
        pending = list(program.body)
        while pending:
            instruction = pending.pop()
            operations.add(instruction.op)
            pending.extend(instruction.body)
        self.assertIn('arm_gather', operations)
        self.assertNotIn('arm_lane_predicate', operations)
        self.assertEqual(program.workspace_bytes, 0)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native SVE required')
class NativeOrderedFoldTests(unittest.TestCase):
    def test_views_tail_and_replay(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'fold')
        for backend in ('c', 'llvm'):
            with jit(fold_rows, compiler=compiler, backend=backend) as kernel:
                for height, channels, taps, stride, dilation, pad in (
                    (9, 33, 3, 1, 1, (2, 0)), (13, 19, 5, 2, 2, (3, 4)),
                    (1, 17, 3, 1, 2, (0, 0)), (0, 17, 3, 1, 1, (3, 2)),
                    (23, 1, 4, 3, 1, (1, 2))):
                    positions = max(0, (height + sum(pad) - dilation * (taps - 1) - 1) // stride + 1)
                    rng = np.random.default_rng(height + channels)
                    data = rng.standard_normal((2, positions, channels * 2, taps)).astype('f4')
                    view = data[:, ::-1, ::-2, ::-1]
                    if positions:
                        view[:, 0, 0, 0] = np.nan
                    with kernel.prepare(view, height, stride, dilation, pad) as prepared:
                        for repeat in range(2):
                            expected = accumulate(view, height, stride, dilation, pad[0])
                            actual = prepared()
                            np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
                            finite = np.isfinite(expected)
                            np.testing.assert_array_equal(actual.view('u4')[finite], expected.view('u4')[finite])
                            if not repeat:
                                view[...] *= np.float32(-.25)

    def test_weighted_source(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'weighted-fold')
        rng = np.random.default_rng(1942)
        patches = rng.standard_normal((2, 6, 35, 3)).astype('f4')[:, :, ::-1, :]
        weight = np.array([.625, -.375, .875], 'f4')
        patches[:, 0, :, 0] = np.nan
        expected = accumulate(patches * weight + .125, 12, 2, 2, 3)
        for backend in ('llvm', 'c'):
            with jit(weighted_fold, compiler=compiler, backend=backend) as kernel:
                actual = kernel(patches, weight, 12)
                np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))
