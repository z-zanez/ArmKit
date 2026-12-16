"""Express two-dimensional block quantization with public shape/reduction APIs."""

import argparse
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, select
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    x = input_tensor('x', (8, 15))
    tiles = x.reshape(2, 4, 3, 5)
    maximum = tiles.abs().max(3, keepdims=True).max(1, keepdims=True)
    scale = select(maximum > 0, maximum / 127., 1.)
    quantized = (tiles / scale).cast('i8', rounding='nearest_even', saturate=True)
    kernel = Kernel('block_quantization', (quantized.reshape(8, 15), scale.squeeze(3).squeeze(1),
                    (quantized.cast('f32') * scale).reshape(8, 15)))
    target = Target.host()
    executable = Compiler().build(kernel, backend=args.backend,
        schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32 * 2, 1)))
    values = np.random.default_rng(952).standard_normal((8, 15)).astype(np.float32)
    values[:4, :5] = 0
    q, scales, restored = executable(x=values)
    for row in range(2):
        for col in range(3):
            index = (slice(row * 4, (row + 1) * 4), slice(col * 5, (col + 1) * 5))
            block = values[index]
            maximum = np.abs(block).max()
            expected_scale = maximum / np.float32(127) if maximum > 0 else np.float32(1)
            expected_q = np.rint(block / expected_scale).astype(np.int8)
            np.testing.assert_equal(scales[row, col], expected_scale)
            np.testing.assert_array_equal(q[index], expected_q)
            np.testing.assert_array_equal(restored[index], expected_q.astype(np.float32) * expected_scale)
            assert np.all(np.abs(restored[index] - block) <= expected_scale * .5001)
    print('BLOCK_QUANTIZATION_PASS', args.backend, 'workspace_bytes=', executable.workspace_bytes)


if __name__ == '__main__': main()
