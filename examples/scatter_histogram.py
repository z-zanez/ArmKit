"""Build a weighted histogram and look its bucket values up in the DSL."""

import argparse
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    base = input_tensor('base', (37,))
    buckets = input_tensor('buckets', (7, 67), 'i32')
    weights = input_tensor('weights', (7, 67))
    enabled = input_tensor('enabled', (7, 67), 'bool')
    histogram = base.scatter(buckets, weights, mask=enabled, reduction='add')
    kernel = Kernel('weighted_histogram', (histogram, histogram.gather(buckets, other=0.), histogram.sum(0)))
    target = Target.host()
    executable = Compiler().build(kernel, backend=args.backend,
        schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32 * 2, 1)))
    rng = np.random.default_rng(291)
    indices = rng.integers(-3, 41, (7, 67), dtype=np.int32)
    values = rng.integers(-7, 13, (7, 67)).astype(np.float32)
    mask = rng.random((7, 67)) > .2
    actual, looked_up, total = executable(base=np.zeros(37, np.float32), buckets=indices, weights=values, enabled=mask)
    valid = mask & (indices >= 0) & (indices < 37)
    expected = np.zeros(37, np.float32)
    np.add.at(expected, indices[valid], values[valid])
    np.testing.assert_array_equal(actual, expected)
    lookup_valid = (indices >= 0) & (indices < 37)
    expected_lookup = np.zeros(indices.shape, np.float32)
    expected_lookup[lookup_valid] = expected[indices[lookup_valid]]
    np.testing.assert_array_equal(looked_up, expected_lookup)
    np.testing.assert_array_equal(total, expected.sum())
    print('SCATTER_HISTOGRAM_PASS', args.backend, 'workspace_bytes=', executable.workspace_bytes)


if __name__ == '__main__': main()
