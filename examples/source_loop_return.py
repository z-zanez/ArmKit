"""Return converged vector state directly from an iterative kernel."""
import argparse
import numpy as np
from aks import Schedule, jit


def converge(values, limit, tolerance):
    value = values
    steps = 0
    for iteration in range(limit):
        if value.abs().max(0) <= tolerance:
            return value, steps, True
        value = value * .5
        steps += 1
    return value, steps, False


def exercise(function):
    values = np.arange(17, dtype='f4')/16
    tolerance = np.array(.125, 'f4')
    for count, factor, steps, converged in ((0,1.,0,False), (2,.25,2,False), (6,.125,3,True)):
        actual = function(values, np.array(count,'i4'), tolerance)
        np.testing.assert_array_equal(actual[0],values*factor)
        assert int(actual[1]) == steps
        assert bool(actual[2]) == converged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('c','llvm'), default='llvm')
    args = parser.parse_args()
    with jit(converge, backend=args.backend, schedule=Schedule()) as fn:
        exercise(fn)
    print('SOURCE_LOOP_RETURN_PASS',args.backend,flush=True)


if __name__ == '__main__': main()
