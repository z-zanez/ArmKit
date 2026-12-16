"""Compose runtime ranges, short-circuit bounds and indexed scalar reduction."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import jit, load_function


def strided_accumulate(x, start, stop, step):
    total = 0.
    count = 0
    for i in range(start, stop, step):
        if 0 <= i < x.shape[0]:
            total += x.gather(i)
            count += 1
    return total, count


def expected(x, start, stop, step):
    values = [x[i] for i in range(start, stop, step) if 0 <= i < len(x)]
    total = np.float32(0)
    for value in values: total = np.float32(total + value)
    return total, len(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    x = np.arange(35, dtype='f4') / 4
    bounds = tuple(np.array(value, 'i4') for value in (-2, 39, 3))
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary) / 'strided-accumulate'
        with jit(strided_accumulate, backend=args.backend) as function:
            with function.prepare(x, *bounds) as call:
                for case in ((-2, 39, 3), (36, -5, -4), (5, 5, 1)):
                    for array, value in zip(bounds, case): array[...] = value
                    actual = call()
                    assert tuple(float(v) for v in actual) == expected(x, *case)
                bounds[-1][...] = 0
                try:
                    call()
                except RuntimeError as error:
                    assert 'status' in str(error)
                else:
                    raise AssertionError('zero step was accepted')
                for array, value in zip(bounds, (-2, 39, 3)): array[...] = value
                call.export(destination)
        with load_function(destination) as deployed:
            assert tuple(float(v) for v in deployed(x, *bounds)) == expected(x, -2, 39, 3)
    print('SOURCE_STRIDED_ACCUMULATE_PASS', args.backend)


if __name__ == '__main__': main()
