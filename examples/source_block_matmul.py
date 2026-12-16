"""A source-level K loop inside each independently owned output tile."""
import argparse

import numpy as np

from aks import Buffer, constant_table, jit, load_block, program_id, store_block


def matmul(a: Buffer, b: Buffer, output: Buffer, rows=16, columns=32, reduction=8):
    row, column = program_id(0) * rows, program_id(1) * columns
    accumulator = constant_table((0.0,)).broadcast_to((rows, columns))
    for k in range((a.extent(1) + reduction - 1) // reduction):
        left = load_block(a, (row, k * reduction), (rows, reduction))
        right = load_block(b, (k * reduction, column), (reduction, columns))
        accumulator = accumulator + left @ right
    store_block(output, (row, column), accumulator)


def exercise(function):
    rng = np.random.default_rng(37)
    a = rng.normal(size=(29, 19)).astype('f4')
    b = rng.normal(size=(19, 47)).astype('f4')
    output = np.empty((29, 47), 'f4')
    entry = function[lambda meta: (
        (meta['a'].shape[0] + meta['rows'] - 1) // meta['rows'],
        (meta['b'].shape[1] + meta['columns'] - 1) // meta['columns'])]
    with entry.prepare(a, b, output) as call:
        for _ in range(2):
            call()
            np.testing.assert_allclose(output, a @ b, rtol=3e-5, atol=3e-5)
            a += np.float32(0.125)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with jit(matmul, backend=args.backend) as function:
        exercise(function)
    print('SOURCE_BLOCK_MATMUL_PASS', args.backend, flush=True)


if __name__ == '__main__':
    main()
