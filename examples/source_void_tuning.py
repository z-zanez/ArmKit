"""Tune a store-only block kernel and validate consecutive in-place updates."""
import argparse
from pathlib import Path

import numpy as np

from aks import Buffer, TuningDatabase, arange, jit, load, program_id, store


def update(state: Buffer, delta, block=32):
    index = program_id(0) * block + arange(block)
    mask = index < state.shape[0]
    value = load(state, index, mask=mask)
    store(state, index, value + delta, mask=mask)


def exercise(function, database):
    state, delta = np.arange(79, dtype='i4'), np.array(2, 'i4')
    initial = state.copy()
    expected = {count: {'state': initial + count * 2} for count in (1, 3)}
    entry = function[lambda meta: ((meta['state'].size + meta['block'] - 1) // meta['block'],)]
    selected = entry.tune(state, delta, reference=None, input_reference=expected,
        rtol=0, atol=0, database=database,
        environment={'memory': 'ordinary CPU buffers', 'example': 'store-only-block-tuning'},
        tuning={'rounds': 2, 'repetitions': 3, 'warmups': 1})
    np.testing.assert_array_equal(state, initial)
    with selected.call as call:
        assert call() is None
        np.testing.assert_array_equal(state, initial + 2)
    with selected.compiled.prepare(state, delta) as call:
        assert call() is None
        np.testing.assert_array_equal(state, initial + 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--database', type=Path, required=True)
    args = parser.parse_args()
    with jit(update, backend=args.backend) as function:
        exercise(function, TuningDatabase(args.database))
    print('SOURCE_VOID_TUNING_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
