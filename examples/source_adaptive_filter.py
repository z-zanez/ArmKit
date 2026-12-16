"""A user-defined source kernel combining nested control flow and prefix output."""

import argparse
import json

import numpy as np

from aks import Schedule, Target, input_tensor, kernel
from aks.runtime import Compiler


@kernel
def center_rows(x):
    return x - x.sum(1, keepdims=True) / float(x.shape[1])


@kernel
def adaptive_filter(x, count, centered):
    if centered:
        state = center_rows(x)
        for i in range(count):
            temporary = state * .5
            state = temporary + .25
    else:
        state = x
    steps = 0
    while state.abs().max(1).max() > 1 and steps < 16:
        state = state * .5
        steps += 1
    return state, state.cumsum(1), steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    values = np.arange(-28, 29, dtype='f4').reshape(3, 19)
    count, centered = np.array(0, 'i4'), np.array(False)
    graph = adaptive_filter.trace(input_tensor('x', (3, 19)), input_tensor('count', (), 'i32'),
                                  input_tensor('centered', (), 'bool'))
    target = Target.host()
    executable = Compiler().build(graph, backend=args.backend,
        schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1)))
    prepared = executable.prepare(x=values, count=count, centered=centered)
    cases, observed = ((False, 0), (True, 0), (True, 3), (True, 6)), []
    for flag, stop in cases:
        centered[...], count[...] = flag, stop
        expected = values - values.sum(1, keepdims=True) / 19 if flag else values.copy()
        if flag:
            for _ in range(stop): expected = expected * .5 + .25
        steps = 0
        while np.max(np.abs(expected)) > 1 and steps < 16:
            expected *= .5
            steps += 1
        result, prefix, iterations = prepared()
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(prefix, np.cumsum(expected, axis=1))
        np.testing.assert_array_equal(iterations, steps)
        observed.append(steps)
    print('SOURCE_ADAPTIVE_FILTER_PASS', args.backend,
          json.dumps(dict(shape=[3, 19], cases=cases, counts=observed, outputs=3,
                          workspace_bytes=executable.workspace_bytes)))


if __name__ == '__main__': main()
