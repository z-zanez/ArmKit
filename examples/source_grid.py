"""Write a tiled transformation and histogram with one source-grid launch."""

import argparse

import numpy as np

from aks import Buffer, arange, atomic_add, jit, load, program_id, store


def transform(values: Buffer, output: Buffer, block=32):
    index = program_id(0) * block + arange(block)
    value = load(values, index, mask=index < values.shape[0], other=0)
    store(output, index, value * 2 + 1, mask=index < output.shape[0])
    return value.sum()


def histogram(values: Buffer, counts: Buffer, block=32):
    index = program_id(0) * block + arange(block)
    active = index < values.shape[0]
    value = load(values, index, mask=active, other=0)
    atomic_add(counts, value % counts.shape[0], 1, mask=active)
    return program_id(0)


def exercise(transform_kernel, histogram_kernel):
    values = np.arange(113, dtype='i4')
    output, counts = np.zeros_like(values), np.zeros(7, 'i4')
    grid = ((values.size + 31) // 32,)
    with transform_kernel[grid].prepare(values, output) as call:
        for _ in range(2):
            call()
            np.testing.assert_array_equal(output, values * 2 + 1)
            values += 1
    histogram_kernel[grid](values, counts)
    np.testing.assert_array_equal(counts, np.bincount(values % counts.size, minlength=counts.size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with jit(transform, backend=args.backend) as first, jit(histogram, backend=args.backend) as second:
        exercise(first, second)
    print('SOURCE_GRID_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
