"""Bounded per-program while updates through the normal source-grid entry."""
import argparse
import numpy as np
from aks import Buffer, jit, program_id, store


def bounded_update(values: Buffer, limit, block=16):
    index = 0
    while index < limit and index < block:
        store(values, program_id(0) * block + index, index)
        index += 1
    return index


def exercise(function):
    values, limit = np.full(64, -1, 'i4'), np.array(0, 'i4')
    with function[4].prepare(values, limit) as call:
        for count in (0, 7, 32, -1):
            values.fill(-1)
            limit[...] = count
            reached = call()
            length = min(16, max(0, count))
            expected = np.full((4, 16), -1, 'i4')
            expected[:, :length] = np.arange(length, dtype='i4')
            np.testing.assert_array_equal(values.reshape(4, 16), expected)
            np.testing.assert_array_equal(reached, np.full(4, length, 'i4'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('c', 'llvm'), default='llvm')
    args = parser.parse_args()
    with jit(bounded_update, backend=args.backend) as function:
        exercise(function)
    print('SOURCE_WHILE_GRID_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
