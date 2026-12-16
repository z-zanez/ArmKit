"""Compose a masked table lookup and row reduction without a preset operator."""

import argparse
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    table = input_tensor('table', (97,))
    ids = input_tensor('ids', (7, 67), 'i32')
    enabled = input_tensor('enabled', (7, 67), 'bool')
    valid = enabled & (ids > -1) & (ids < 97)
    values = table.gather(ids, mask=valid, other=0.)
    kernel = Kernel('masked_lookup', (values, values.sum(1), valid))
    target = Target.host()
    executable = Compiler().build(kernel, backend=args.backend,
        schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32 * 2, 1)))
    rng = np.random.default_rng(9203)
    source = np.arange(97, dtype=np.float32)[::-1]
    indices = rng.integers(-7, 105, (7, 67), dtype=np.int32)
    mask = rng.random((7, 67)) > .25
    gathered, sums, actual_valid = executable(table=source, ids=indices, enabled=mask)
    expected_valid = mask & (indices >= 0) & (indices < source.size)
    expected = np.zeros(indices.shape, np.float32)
    expected[expected_valid] = source[indices[expected_valid]]
    np.testing.assert_array_equal(gathered, expected)
    np.testing.assert_array_equal(sums, expected.sum(1))
    np.testing.assert_array_equal(actual_valid, expected_valid)
    print('MASKED_LOOKUP_PASS', args.backend, 'workspace_bytes=', executable.workspace_bytes)


if __name__ == '__main__': main()
