"""Describe one expression; the compiler partitions rows onto persistent workers."""

import argparse
import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.pool import NativePool
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--buffer-checks', choices=('python', 'native'), default='python')
    parser.add_argument('--dispatch', choices=('ctypes', 'native'), default='ctypes')
    args = parser.parse_args()
    compiler = Compiler()
    values = np.random.default_rng(17).standard_normal((137, 129)).astype(np.float32)
    x = input_tensor('x', values.shape)
    centered = x - x.sum(1, keepdims=True) / 129
    variance = (centered * centered).sum(1, keepdims=True) / 129
    kernel = Kernel('automatic_normalization', centered / (variance + 1e-5).sqrt())
    with NativePool(args.workers, compiler=compiler) as pool:
        executable = compiler.build(kernel, backend=args.backend, pool=pool,
            schedule=Schedule(matrix_engine='sve', threads=args.workers, task_rows=32,
                              tile=(1, pool.target.sve_bits // 16, 1)))
        prepared = executable.prepare_launch(x=values, buffer_checks=args.buffer_checks, dispatch=args.dispatch)
        for _ in range(2):
            output, = prepared()
            reference_centered = values - values.mean(1, keepdims=True)
            reference = reference_centered / np.sqrt((reference_centered ** 2).mean(1, keepdims=True) + 1e-5)
            np.testing.assert_allclose(output, reference, rtol=3e-5, atol=3e-5)
            values *= .5
        print('AUTOMATIC_NORMALIZATION_PASS', args.backend, 'tasks=', len(executable.plan.tasks),
              'checks=', prepared.buffer_checks, 'dispatch=', prepared.dispatch,
              'artifacts=', len({child.library for child in executable.children}), 'workers=', pool.workers)


if __name__ == '__main__': main()
