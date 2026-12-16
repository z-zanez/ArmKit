"""Measure and cache a complete mutable grid, then replay the selected code."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import Buffer, Schedule, TuningDatabase, jit, load, program_id, store
from aks.pool import NativePool


def update(values: Buffer, amount):
    index = program_id(0)
    value = load(values, index) + amount
    store(values, index, value)
    return value


def exercise(function, database):
    values, amount = np.arange(7, dtype='i4'), np.array(2, 'i4')
    reference = {n: values + 2*n for n in (1, 3)}
    modified = {n: {'values': value.copy()} for n, value in reference.items()}
    for hit in (False, True):
        result = function[7].tune(values, amount, reference=reference, input_reference=modified,
            rtol=0, atol=0, database=database,
            environment={'memory': 'ordinary allocation', 'scope': 'whole-grid-tutorial'},
            tuning={'rounds': 2, 'repetitions': 3, 'warmups': 1})
        assert result.reused == hit
        np.testing.assert_array_equal(values, np.arange(7))
        result.call.close()
    with result.compiled.prepare(values, amount) as call:
        np.testing.assert_array_equal(call(), np.arange(7)+2)
        np.testing.assert_array_equal(call(), np.arange(7)+4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory, NativePool(2) as pool:
        database = TuningDatabase(Path(directory)/'grid.sqlite')
        with jit(update, pool=pool, backend=args.backend, schedule=Schedule()) as function:
            exercise(function, database)
    print('SOURCE_GRID_TUNING_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
