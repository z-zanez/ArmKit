"""Store-only rectangular grid kernels need no explicit return value."""
import argparse

import numpy as np

from aks import Buffer, jit, load_block, program_id, store_block


def transform(source: Buffer, destination: Buffer, rows=3, columns=8):
    origin = (program_id(0) * rows, program_id(1) * columns)
    values = load_block(source, origin, (rows, columns))
    store_block(destination, origin, values * 2 + 1)


def exercise(function):
    source = np.arange(7 * 19, dtype='f4').reshape(7, 19)
    destination = np.empty_like(source)
    entry = function[lambda meta: (
        (meta['source'].shape[0] + meta['rows'] - 1) // meta['rows'],
        (meta['source'].shape[1] + meta['columns'] - 1) // meta['columns'])]
    with entry.prepare(source, destination) as call:
        for _ in range(2):
            assert call() is None
            np.testing.assert_array_equal(destination, source * 2 + 1)
            source += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with jit(transform, backend=args.backend) as function:
        exercise(function)
    print('SOURCE_STORE_GRID_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
