"""Compose half storage, FP32 reductions and a half output without a custom kernel."""

import argparse
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    x = input_tensor('x', (7, 67), 'f16')
    wide = x.cast('f32')
    rms = ((wide * wide).sum(axis=1, keepdims=True) / 67. + 1e-5).sqrt()
    kernel = Kernel('half_rms_normalization', (wide / rms).cast('f16'))
    target = Target.host()
    exe = Compiler().build(kernel, backend=args.backend,
        schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 16, 1)))
    values = np.random.default_rng(92518).normal(size=(7, 134)).astype('f2')[:, ::2]
    actual, = exe(x=values)
    fp32 = values.astype('f4')
    squares = fp32 * fp32
    total = np.zeros((7, 1), 'f4')
    for column in range(67): total += squares[:, column:column+1]
    reference = (fp32 / np.sqrt(total / np.float32(67) + np.float32(1e-5))).astype('f2')
    np.testing.assert_array_equal(actual, reference)
    print('HALF_RMS_NORMALIZATION_PASS', args.backend, 'workspace_bytes=', exe.workspace_bytes)


if __name__ == '__main__': main()
