"""Rectangular program tiles with automatic boundary masking and replay."""
import argparse

import numpy as np

from aks import Buffer, jit, load_block, program_id, store_block


def transform(source: Buffer, destination: Buffer, rows=3, columns=8):
    origin = (program_id(0) * rows, program_id(1) * columns)
    values = load_block(source, origin, (rows, columns))
    store_block(destination, origin, values * 2 + 1)
    return values.sum(1).sum(0)


def exercise(function):
    source = np.arange(7 * 19, dtype='f4').reshape(7, 19)
    destination = np.empty_like(source)
    entry = function[lambda meta: (
        (meta['source'].shape[0] + meta['rows'] - 1) // meta['rows'],
        (meta['source'].shape[1] + meta['columns'] - 1) // meta['columns'])]
    with entry.prepare(source, destination) as call:
        for _ in range(2):
            totals = call()
            np.testing.assert_array_equal(destination, source * 2 + 1)
            expected = np.array([[source[i:i + 3, j:j + 8].sum() for j in range(0, 19, 8)]
                                 for i in range(0, 7, 3)], 'f4')
            np.testing.assert_array_equal(totals, expected)
            source += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with jit(transform, backend=args.backend) as function:
        exercise(function)
    print('SOURCE_BLOCK_GRID_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
