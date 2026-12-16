"""A custom multistage function through the ordinary source JIT entry."""

import argparse

import numpy as np

from aks import jit
from aks.pool import NativePool


def mlp(x, a, b, bias):
    return ((x + 1) @ a + bias).relu() @ b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    rng = np.random.default_rng(341)
    x, a, b, bias = (rng.normal(size=s).astype('f4') / 4
                     for s in ((5, 7), (7, 11), (11, 3), (11,)))
    with NativePool(2) as pool:
        function = jit(mlp, pool=pool, backend=args.backend)
        compiled = function.compile(x, a, b, bias)
        call = compiled.prepare(x, a, b, bias)
        for _ in range(3):
            expected = np.maximum((x.astype('f8')+1) @ a.astype('f8') + bias, 0) @ b.astype('f8')
            np.testing.assert_allclose(call(), expected, rtol=3e-5, atol=3e-5)
            x *= .5
        print('SOURCE_MLP_PASS', args.backend, [s.matrix_engine for s in compiled.stage_schedules])


if __name__ == '__main__': main()
