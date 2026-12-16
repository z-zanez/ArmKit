"""Compose a symbolic five-point stencil using basic tensor slices."""

import argparse
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    x = input_tensor('x', ('M', 'N'))
    result = x[1:-1, 1:-1] * -4 + x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:]
    kernel = Kernel('five_point_stencil', result)
    target = Target.host()
    compiler = Compiler()
    schedule = Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 16, 1))
    for shape in ((17, 39), (3, 3), (2, 19)):
        values = np.random.default_rng(919).standard_normal(shape).astype(np.float32)[:, ::-1]
        executable = compiler.build(kernel.bind({'x': values}), backend=args.backend, schedule=schedule)
        actual = executable(x=values)[0]
        expected = values[1:-1, 1:-1] * np.float32(-4)
        for neighbor in (values[:-2, 1:-1], values[2:, 1:-1], values[1:-1, :-2], values[1:-1, 2:]):
            expected = expected + neighbor
        np.testing.assert_array_equal(actual, expected)
        print('FIVE_POINT_STENCIL_PASS', args.backend, shape, 'workspace_bytes=', executable.workspace_bytes)


if __name__ == '__main__': main()
