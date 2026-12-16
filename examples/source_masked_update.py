"""Masked indexed updates through source JIT, prepared replay and export."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import Buffer, Schedule, atomic_add, atomic_load, jit, load_function


def update(values: Buffer, indices, increment, active):
    previous = atomic_add(values, indices, increment, mask=active, other=-1)
    return previous, atomic_load(values, indices, mask=active, other=-1)


def exercise(function):
    values = np.array([10, 20, 30], 'i4')
    indices = np.array([0, 1, 0, 999], 'i4')
    increment, active = np.array(2, 'i4'), np.array([True, True, True, False])
    old, current = function(values, indices, increment, active)
    np.testing.assert_array_equal(old, [10, 20, 12, -1])
    np.testing.assert_array_equal(current, [14, 22, 14, -1])
    np.testing.assert_array_equal(values, [14, 22, 30])
    return values, indices, increment, active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        with jit(update, backend=args.backend, schedule=Schedule()) as function:
            arrays = exercise(function)
            compiled = function.compile(*arrays)
            with compiled.prepare(*arrays) as replay:
                old, current = replay()
                np.testing.assert_array_equal(old, [14, 22, 16, -1])
                np.testing.assert_array_equal(current, [18, 24, 18, -1])
            destination = compiled.export(Path(temporary) / 'masked-update')
        with load_function(destination) as deployed:
            exercise(deployed)
    print('SOURCE_MASKED_UPDATE_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
