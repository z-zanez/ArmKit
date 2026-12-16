"""Data-dependent early convergence through the normal source-function API."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import jit, load_function


def refine(x, maximum_steps, tolerance):
    value = x
    updates = 0
    for i in range(maximum_steps):
        if value.abs().max(1).max() <= tolerance:
            break
        if i % 2 == 1:
            continue
        value *= .5
        updates += 1
    return value, updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    x = np.arange(35, dtype='f4').reshape(5, 7) / 8
    maximum_steps = np.array(2147483647, 'i4')
    tolerance = np.array(.25, 'f4')
    expected, updates = x.copy(), 0
    while np.max(np.abs(expected)) > float(tolerance):
        expected *= .5
        updates += 1

    def check(result):
        np.testing.assert_array_equal(result[0], expected)
        np.testing.assert_array_equal(result[1], updates)

    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary)/'refinement'
        with jit(refine, backend=args.backend) as function:
            with function.prepare(x, maximum_steps, tolerance) as call:
                check(call())
                check(call())
                call.export(destination)
        with load_function(destination) as deployed:
            check(deployed(x, maximum_steps, tolerance))
    print('SOURCE_EARLY_STOP_EXAMPLE_PASS', args.backend, 'updates', updates)


if __name__ == '__main__': main()
