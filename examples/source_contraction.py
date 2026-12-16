"""Contract feature axes, then fuse bias and activation through the ordinary DSL."""
import argparse
import numpy as np
from aks import jit, linalg


def projected_features(features, weights, bias):
    return (linalg.tensordot(features, weights, axes=([1, 2], [0, 1])) + bias).relu()


def exercise(function):
    rng = np.random.default_rng(47)
    features = rng.normal(size=(5, 3, 8)).astype('f4')[:, :, ::-1]
    weights = rng.normal(size=(3, 8, 7)).astype('f4')
    bias = rng.normal(size=(7,)).astype('f4')
    with function.prepare(features, weights, bias) as call:
        for _ in range(2):
            expected = np.maximum(np.tensordot(features, weights, axes=([1, 2], [0, 1])) + bias, 0)
            np.testing.assert_allclose(call(), expected, rtol=2e-5, atol=2e-5)
            features *= .5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('c', 'llvm'), default='llvm')
    args = parser.parse_args()
    with jit(projected_features, backend=args.backend) as function:
        exercise(function)
    print('SOURCE_CONTRACTION_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
