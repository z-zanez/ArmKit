"""Decode signed four-bit weights and compose matrix multiplication and scales."""
import argparse
import numpy as np
from aks import jit, unpack_bits


def packed_projection(x, weights, scale, bias):
    decoded = unpack_bits(weights, bits=4, signed=True, count=bias.shape[0])
    return ((x @ decoded).cast('f32') * scale + bias).relu()


def exercise(function):
    rng = np.random.default_rng(71)
    x = rng.integers(-8, 8, (3, 9), dtype='i1')[:, ::-1]
    weights = rng.integers(-8, 8, (9, 17), dtype='i1')
    packed = np.zeros((9, 9), 'u1')
    scale = np.linspace(.01, .02, 17, dtype='f4')
    bias = np.linspace(-1, 1, 17, dtype='f4')
    with function.prepare(x, packed, scale, bias) as call:
        for iteration in range(2):
            if iteration:
                x[:] = -x
                weights[:] = np.clip(weights + 1, -8, 7)
            packed[:, :] = 0
            for column in range(17):
                packed[:, column // 2] |= (weights[:, column].astype('u1') & 15) << (4 * (column % 2))
            expected = np.maximum((x.astype('i4') @ weights.astype('i4')).astype('f4') * scale + bias, 0)
            np.testing.assert_allclose(call(), expected, atol=2e-6, rtol=2e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('c', 'llvm'), default='llvm')
    args = parser.parse_args()
    with jit(packed_projection, backend=args.backend) as function:
        exercise(function)
    print('SOURCE_PACKED_PROJECTION_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
