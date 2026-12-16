"""Stateless dropout with source JIT, prepared replay and offline deployment."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import arange, jit, load_function, rand, select


def dropout(x, seed, base):
    offsets = arange(x.shape[0]) + base
    keep = rand(seed, offsets) >= .25
    return select(keep, x * (1. / .75), 0.), keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    x = np.linspace(-1, 1, 131, dtype='f4')
    seed, base = np.array(42, 'i4'), np.array(0, 'i4')
    with tempfile.TemporaryDirectory() as temporary:
        with jit(dropout, backend=args.backend) as function:
            with function.prepare(x, seed, base) as call:
                output, mask = (a.copy() for a in call())
                np.testing.assert_array_equal(output, np.where(mask, x*np.float32(1/.75), 0.))
                for actual, expected in zip(call(), (output, mask)):
                    np.testing.assert_array_equal(actual, expected)
                base[...] = x.size
                next_output, next_mask = (a.copy() for a in call())
                assert not np.array_equal(mask, next_mask)
                destination = Path(temporary)/'dropout'
                call.export(destination)
        with load_function(destination) as deployed:
            for actual, expected in zip(deployed(x, seed, base), (next_output, next_mask)):
                np.testing.assert_array_equal(actual, expected)
    print('SOURCE_DROPOUT_EXAMPLE_PASS', args.backend, 'kept', int(mask.sum()))


if __name__ == '__main__': main()
