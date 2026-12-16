"""Caller-owned updates through ordinary JIT, prepared replay and deployment."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import Buffer, Schedule, atomic_add, atomic_load, jit, load_function


def update(values: Buffer, increment):
    previous = atomic_add(values, 0, increment)
    return previous, atomic_load(values, 0)


def exercise(function):
    values, increment = np.array([5, 19, 23], 'i4'), np.array(2, 'i4')
    for previous in (5, 7, 9):
        actual = function(values, increment)
        assert tuple(int(a) for a in actual) == (previous, previous + 2)
        np.testing.assert_array_equal(values, [previous + 2, 19, 23])
    return values, increment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        with jit(update, backend=args.backend, schedule=Schedule()) as function:
            values, increment = exercise(function)
            compiled = function.compile(values, increment)
            with compiled.prepare(values, increment) as replay:
                assert tuple(int(a) for a in replay()) == (11, 13)
                assert tuple(int(a) for a in replay()) == (13, 15)
            destination = compiled.export(Path(temporary)/'update')
        with load_function(destination) as deployed:
            exercise(deployed)
    print('SOURCE_MUTABLE_UPDATE_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
