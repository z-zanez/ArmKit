"""Use loop completion to distinguish convergence from an exhausted budget."""

import argparse
import numpy as np

from aks import Schedule, jit


def converge(values, limit, tolerance):
    value = values
    steps = 0
    converged = True
    for iteration in range(limit):
        if value.abs().max(0) <= tolerance:
            break
        value = value * .5
        steps += 1
    else:
        converged = False
    return value, steps, converged


def exercise(function):
    values = np.arange(17, dtype='f4') / 16
    tolerance = np.array(.125, 'f4')
    for limit in (0, 2, 6):
        expected, steps, converged = values.copy(), 0, True
        for _ in range(limit):
            if np.abs(expected).max() <= tolerance: break
            expected *= .5
            steps += 1
        else:
            converged = False
        actual = function(values, np.array(limit, 'i4'), tolerance)
        np.testing.assert_array_equal(actual[0], expected)
        assert int(actual[1]) == steps
        assert bool(actual[2]) == converged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('c', 'llvm'), default='llvm')
    args = parser.parse_args()
    with jit(converge, backend=args.backend, schedule=Schedule()) as function:
        exercise(function)
    print('SOURCE_LOOP_COMPLETION_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
