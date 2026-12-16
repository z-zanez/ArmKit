"""Compose runtime thresholds, NaN checks and multiple outputs using source JIT."""

import argparse
import numpy as np
from aks import jit, select


def threshold_filter(x, threshold):
    present = x == x
    positive = select(x >= threshold, x - threshold, 0.)
    negative = select(x <= -threshold, x + threshold, positive)
    return select(present, negative, 0.), present


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    function = jit(threshold_filter, backend=args.backend)
    x = np.resize(np.array([-np.inf, -2., -1., -0., 0., 1., 2., np.inf, np.nan], 'f4'), (3, 35))[:, ::-1]
    threshold = np.array(1., 'f4')
    compiled = function.compile(x, threshold)
    call = compiled.prepare(x, threshold)
    for value in (1., .5, 2.):
        threshold[...] = value
        output, present = call()
        expected = np.where(np.isnan(x), 0., np.sign(x)*np.maximum(np.abs(x)-value, 0.))
        np.testing.assert_array_equal(output, expected)
        np.testing.assert_array_equal(present, ~np.isnan(x))
        assert function.compile(x, threshold) is compiled
    print('SOURCE_THRESHOLD_FILTER_PASS', args.backend)


if __name__ == '__main__': main()
