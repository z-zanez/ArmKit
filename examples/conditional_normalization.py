"""Choose a runtime iterative normalization or identity using existing regions."""

import argparse
import json

import numpy as np

from aks import Kernel, Schedule, Target, cond, for_loop, input_tensor
from aks.runtime import Compiler


CASES = ((False, 3), (True, 3), (True, 0), (True, 5))


def make_kernel():
    x, count = input_tensor('x', ('B', 'N')), input_tensor('count', (), 'i32')
    enabled = input_tensor('enabled', (), 'bool')
    def step(i, state):
        prefix = (state + .125).cumsum(1)
        return prefix / (prefix.max(1, keepdims=True) + 1)
    result = cond(enabled, lambda value, steps: for_loop(steps, value, step),
                  lambda value, steps: value, captures=(x, count))
    return Kernel('conditional_normalization', (result, result.sum(1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    x = (np.arange(57, dtype='f4').reshape(3, 19) % 9) / 8
    count, enabled = np.array(0, 'i4'), np.array(False)
    kernel = make_kernel().bind(dict(x=x, count=count, enabled=enabled))
    target = Target.host()
    executable = Compiler().build(kernel, backend=args.backend,
        schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1)))
    prepared = executable.prepare(x=x, count=count, enabled=enabled)
    for selected, steps in CASES:
        enabled[...], count[...] = selected, steps
        expected = x.copy()
        for _ in range(steps if selected else 0):
            prefix = np.cumsum(expected + .125, axis=1, dtype='f4')
            expected = prefix / (prefix.max(axis=1, keepdims=True) + 1)
        actual, summary = prepared()
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(summary, expected.sum(axis=1), rtol=1e-6, atol=0)
    print('CONDITIONAL_NORMALIZATION_PASS', args.backend,
          json.dumps(dict(shape=[3, 19], cases=CASES, outputs=2, workspace_bytes=executable.workspace_bytes)))


if __name__ == '__main__': main()
