"""Compose matrix and coordinate-dependent vector stages in one grid launch."""

import argparse

import numpy as np

from aks import jit, program_id
from aks.pool import NativePool


def projection(a, b, bias):
    result = (a @ b + bias) * (program_id(0).cast('f32') + 1.0)
    return result, result.sum(1)


def exercise(function):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(5, 7)).astype('f4')
    b = rng.normal(size=(7, 11)).astype('f4')
    bias = rng.normal(size=(11,)).astype('f4')
    compiled = function[4].compile(a, b, bias)
    assert compiled.core.schedule is None
    assert {s.matrix_engine for s in compiled.core.stage_schedules} == {'sme', 'sve'}
    with compiled.prepare(a, b, bias) as call:
        for _ in range(2):
            result, sums = call()
            expected = (a.astype('f8') @ b.astype('f8') + bias)[None] * np.arange(1, 5)[:, None, None]
            np.testing.assert_allclose(result, expected, rtol=3e-5, atol=3e-5)
            np.testing.assert_allclose(sums, expected.sum(2), rtol=3e-5, atol=3e-5)
            a *= .5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with NativePool(2) as pool, jit(projection, pool=pool, backend=args.backend) as function:
        exercise(function)
    print('SOURCE_GRID_COMPOSITION_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
