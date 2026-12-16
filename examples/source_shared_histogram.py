"""Share an atomic histogram across explicit joined native-pool tasks."""
import argparse
from contextlib import ExitStack

import numpy as np

from aks import Buffer, atomic_add, jit
from aks.pool import NativePool
from aks.runtime import Compiler


def accumulate(histogram: Buffer, bins):
    return atomic_add(histogram, bins, 1)


def exercise(function, pool):
    histogram = np.zeros(4, 'i4')
    bins = [np.array([0, 1, 0, 2, 3, 1], 'i4'), np.array([2, 0, 3, 1, 3, 0], 'i4'),
            np.array([3, 2, 1, 0, 1, 2], 'i4')]
    expected = np.bincount(np.concatenate(bins), minlength=4)
    with ExitStack() as stack:
        calls = [stack.enter_context(function.prepare(histogram, indices)) for indices in bins]
        batch = pool.prepare([call.native_call for call in calls], shared=(histogram,))
        for iteration in range(2):
            outputs = batch()
            np.testing.assert_array_equal(histogram, expected * (iteration + 1))
            for index in range(4):
                observed = np.concatenate([result[0][indices == index] for result, indices in zip(outputs, bins)])
                np.testing.assert_array_equal(np.sort(observed),
                    np.arange(iteration * expected[index], (iteration + 1) * expected[index]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    compiler = Compiler()
    with NativePool(4, compiler=compiler) as pool:
        with jit(accumulate, compiler=compiler, backend=args.backend) as function:
            exercise(function, pool)
    print('SOURCE_SHARED_HISTOGRAM_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
