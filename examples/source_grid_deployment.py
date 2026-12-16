"""Export a mixed SME/SVE grid and consume it after closing the source function."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from aks import jit, load_function
from aks.pool import NativePool
from examples.source_grid_composition import projection


def exercise(function, destination, pool):
    a, b, bias = np.arange(15, dtype='f4').reshape(3, 5), np.ones((5, 7), 'f4'), np.arange(7, dtype='f4')
    compiled = function[4].compile(a, b, bias)
    compiled.export(destination)
    function.close()
    with load_function(destination, pool=pool) as loaded:
        with loaded.prepare(a, b, bias) as call:
            for _ in range(2):
                result, sums = call()
                expected = (a @ b + bias)[None] * np.arange(1, 5)[:, None, None]
                np.testing.assert_allclose(result, expected, rtol=3e-5, atol=3e-5)
                np.testing.assert_allclose(sums, expected.sum(2), rtol=3e-5, atol=3e-5)
                a *= .5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory, NativePool(2) as pool, \
            jit(projection, backend=args.backend, pool=pool) as function:
        exercise(function, Path(directory)/'projection', pool)
    print('SOURCE_GRID_DEPLOYMENT_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
