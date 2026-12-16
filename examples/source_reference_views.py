"""Update a sliced/transposed reference without copying caller-owned storage."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import Buffer, Schedule, jit, load, store, load_function


def update(values: Buffer, indices, replacements, active):
    columns = values[1:, ::-2].T.reshape(-1)
    previous = load(columns, indices, mask=active)
    store(columns, indices, replacements, mask=active)
    return previous, load(columns, indices, mask=active)


def exercise(function):
    values = np.arange(15, dtype='i4').reshape(3, 5)
    indices = np.array([0, 1, 4, 999], 'i4')
    replacements, active = np.array([31, 32, 33, 34], 'i4'), np.array([True, True, True, False])
    before, after = function(values, indices, replacements, active)
    np.testing.assert_array_equal(before, [9, 14, 5, 0])
    np.testing.assert_array_equal(after, [31, 32, 33, 0])
    np.testing.assert_array_equal(values, [[0, 1, 2, 3, 4], [33, 6, 7, 8, 31], [10, 11, 12, 13, 32]])
    return values, indices, replacements, active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        with jit(update, backend=args.backend, schedule=Schedule()) as function:
            arrays = exercise(function)
            compiled = function.compile(*arrays)
            with compiled.prepare(*arrays) as replay:
                arrays[2][...] += 10
                before, after = replay()
                np.testing.assert_array_equal(before, [31, 32, 33, 0])
                np.testing.assert_array_equal(after, [41, 42, 43, 0])
            destination = compiled.export(Path(temporary) / 'reference-views')
        with load_function(destination) as deployed:
            exercise(deployed)
    print('SOURCE_REFERENCE_VIEWS_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
