"""Compose cumulative energy, normalization and summary without custom lowering."""

import argparse
import json

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.runtime import Compiler


def make_kernel():
    x = input_tensor('x', ('B', 'T', 'D'))
    energy = (x * x).cumsum(axis=1)
    normalizer = energy.max(axis=1, keepdims=True) + 1
    return Kernel('prefix_normalization', (energy / normalizer, energy.sum(axis=2)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    values = (np.random.default_rng(92761).integers(-8, 9, (3, 7, 33)) / 8).astype('f4')
    kernel = make_kernel().bind({'x': values})
    target = Target.host()
    executable = Compiler().build(kernel, backend=args.backend,
        schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1)))
    prepared = executable.prepare(x=values)
    for offset in (0., .25):
        values += offset
        energy = np.cumsum(values * values, axis=1, dtype='f4')
        normalized, summary = prepared()
        np.testing.assert_allclose(normalized, energy / (energy.max(axis=1, keepdims=True) + 1), rtol=1e-6, atol=0)
        np.testing.assert_array_equal(summary, energy.sum(axis=2))
    print('PREFIX_NORMALIZATION_PASS', args.backend,
          json.dumps(dict(shape=[3, 7, 33], replays=2, outputs=2, workspace_bytes=executable.workspace_bytes)))


if __name__ == '__main__': main()
