"""Data-dependent rescaling composed with scan and reductions in one kernel."""

import argparse
import json

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, while_loop
from aks.runtime import Compiler


def make_kernel():
    x = input_tensor('x', ('B', 'N'))
    start, limit = input_tensor('start', (), 'i32'), input_tensor('limit', ())
    result, steps = while_loop(lambda s, i, threshold: s.abs().max(1).max() > threshold,
        (x, start), lambda s, i, threshold: (s * .5, i + 1), captures=(limit,))
    return Kernel('adaptive_rescaling', (result, steps, result.cumsum(1), result.sum(1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    values = np.arange(-28, 29, dtype='f4').reshape(3, 19)
    threshold = np.array(1, 'f4')
    arrays = dict(x=values, start=np.array(0, 'i4'), limit=threshold)
    kernel = make_kernel().bind(arrays)
    target = Target.host()
    executable = Compiler().build(kernel, backend=args.backend,
        schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1)))
    prepared = executable.prepare(**arrays)
    bounds, counts = (64., 1., .5, 2.), []
    for bound in bounds:
        threshold[...] = bound
        expected, count = values.copy(), 0
        while np.max(np.abs(expected)) > bound:
            expected *= .5
            count += 1
        result, steps, prefix, summary = prepared()
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(steps, count)
        np.testing.assert_array_equal(prefix, np.cumsum(expected, axis=1))
        np.testing.assert_array_equal(summary, expected.sum(1))
        counts.append(count)
    print('ADAPTIVE_RESCALING_PASS', args.backend,
          json.dumps(dict(shape=[3, 19], thresholds=bounds, counts=counts,
                          outputs=4, workspace_bytes=executable.workspace_bytes)))


if __name__ == '__main__': main()
