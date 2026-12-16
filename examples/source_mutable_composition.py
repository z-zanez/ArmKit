"""Default mixed-engine JIT with ordered caller-owned state updates."""
import argparse

import numpy as np

from aks import Buffer, jit, load, store


def projection(x, weight, statistics: Buffer):
    visits = load(statistics, 0)
    store(statistics, 0, visits + 1)
    result = (x * (visits + 1)) @ weight
    store(statistics, 1, result.sum(1).sum(0))
    return result, visits


def exercise(function):
    x = np.arange(6, dtype='f4').reshape(2, 3)
    weight = np.ones((3, 2), 'f4')
    statistics = np.zeros(2, 'f4')
    compiled = function.compile(x, weight, statistics)
    with compiled.prepare(x, weight, statistics) as replay:
        for step in range(3):
            result, visits = replay()
            expected = (x * (step + 1)) @ weight
            np.testing.assert_array_equal(result, expected)
            np.testing.assert_array_equal(statistics, [step + 1, expected.sum()])
            assert visits == step
    return compiled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    with jit(projection, backend=args.backend) as function:
        compiled = exercise(function)
        print('SOURCE_MUTABLE_COMPOSITION_PASS', args.backend,
              [s.matrix_engine for s in compiled.stage_schedules], flush=True)


if __name__ == '__main__': main()
