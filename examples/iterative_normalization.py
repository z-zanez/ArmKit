"""Compose a runtime loop with scan, normalization and a carried summary."""

import argparse
import json

import numpy as np

from aks import Kernel, Schedule, Target, for_loop, input_tensor
from aks.runtime import Compiler


def make_kernel():
    x, delta = input_tensor('x', ('B', 'N')), input_tensor('delta', ('B', 'N'))
    count = input_tensor('count', (), 'i32')
    def body(iteration, state, summary, update):
        prefix = (state + update).cumsum(1)
        normalized = prefix / (prefix.max(1, keepdims=True) + 1)
        return normalized, summary + normalized.sum(1)
    return Kernel('iterative_normalization', for_loop(count, (x, x.sum(1) * 0), body, captures=(delta,)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    x = (np.arange(3 * 19, dtype='f4').reshape(3, 19) % 9) / 8
    delta = np.full(x.shape, .125, 'f4')
    count = np.array(3, 'i4')
    kernel = make_kernel().bind(dict(x=x, delta=delta, count=count))
    target = Target.host()
    executable = Compiler().build(kernel, backend=args.backend,
        schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1)))
    prepared = executable.prepare(x=x, delta=delta, count=count)
    for steps in (3, 5):
        count[...] = steps
        state, summary = x.copy(), np.zeros(3, 'f4')
        for _ in range(steps):
            prefix = np.cumsum(state + delta, axis=1, dtype='f4')
            state = prefix / (prefix.max(axis=1, keepdims=True) + 1)
            summary += state.sum(axis=1)
        actual, total = prepared()
        np.testing.assert_array_equal(actual, state)
        np.testing.assert_allclose(total, summary, rtol=1e-6, atol=0)
    print('ITERATIVE_NORMALIZATION_PASS', args.backend,
          json.dumps(dict(shape=[3, 19], trip_counts=[3, 5], outputs=2, workspace_bytes=executable.workspace_bytes)))


if __name__ == '__main__': main()
