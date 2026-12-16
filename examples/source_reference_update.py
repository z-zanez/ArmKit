"""Masked ordinary loads/stores with JIT, prepared replay and export/reload."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import Buffer, Schedule, jit, load, store, load_function


def update(values: Buffer, indices, replacements, active):
    previous = load(values, indices, mask=active)
    store(values, indices, replacements, mask=active)
    return previous, load(values, indices, mask=active)


def exercise(function):
    values = np.array([1, 2, 3], 'u1')
    indices = np.array([0, 1, 0, 999], 'i4')
    replacements, active = np.array([7, 8, 9, 10], 'u1'), np.array([True, True, True, False])
    before, after = function(values, indices, replacements, active)
    np.testing.assert_array_equal(before, [1, 2, 1, 0])
    np.testing.assert_array_equal(after, [9, 8, 9, 0])
    np.testing.assert_array_equal(values, [9, 8, 3])
    return values, indices, replacements, active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        with jit(update, backend=args.backend, schedule=Schedule()) as function:
            arrays = exercise(function)
            compiled = function.compile(*arrays)
            arrays[2][...] = [2, 4, 6, 8]
            with compiled.prepare(*arrays) as replay:
                before, after = replay()
                np.testing.assert_array_equal(before, [9, 8, 9, 0])
                np.testing.assert_array_equal(after, [6, 4, 6, 0])
            destination = compiled.export(Path(temporary) / 'reference-update')
        with load_function(destination) as deployed:
            exercise(deployed)
    print('SOURCE_REFERENCE_UPDATE_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
