"""Tune and cache a source function without managing internal kernel names."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import Buffer, Schedule, TuningDatabase, atomic_add, jit


def update(values: Buffer, amount):
    return atomic_add(values, 0, amount)


def exercise(function, database):
    values, amount = np.array([5, 19, 23], 'i4'), np.array(2, 'i4')
    reference = {n: np.array(5+2*(n-1), 'i4') for n in (1, 3)}
    modified = {n: {'values': np.array([5+2*n, 19, 23], 'i4')} for n in (1, 3)}
    for hit in (False, True):
        result = function.tune(values, amount, reference=reference, input_reference=modified,
            rtol=0, atol=0, database=database,
            environment={'memory': 'ordinary allocation', 'scope': 'source-tuning-tutorial'},
            tuning={'rounds': 2, 'repetitions': 3, 'warmups': 1})
        assert result.reused == hit
        np.testing.assert_array_equal(values, [5, 19, 23])
        result.call.close()
    with result.compiled.prepare(values, amount) as call:
        assert int(call()) == 5
        assert int(call()) == 7
    np.testing.assert_array_equal(values, [9, 19, 23])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        database = TuningDatabase(Path(directory)/'tuning.sqlite')
        with jit(update, backend=args.backend, schedule=Schedule()) as function:
            exercise(function, database)
    print('SOURCE_TUNING_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
