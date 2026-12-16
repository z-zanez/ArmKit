"""Compose normalization forward and explicit backward in one DSL graph."""

import argparse

import numpy as np

from aks import Schedule, Target, input_tensor, kernel, nn


@kernel
def layer_training(x, gradient, weight, bias):
    output, mean, rstd = nn.layer_norm(x, weight, bias)
    dx, dweight, dbias = nn.layer_norm_backward(x, gradient, mean, rstd, weight)
    return output, dx, dweight, dbias


def main():
    from aks.runtime import Compiler
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    rng = np.random.default_rng(640)
    inputs = {name: rng.normal(size=shape).astype('f4') for name, shape in
              (('x', (7, 67)), ('gradient', (7, 67)), ('weight', (67,)), ('bias', (67,)))}
    graph = layer_training.trace(*(input_tensor(name, array.shape) for name, array in inputs.items()))
    x, grad, weight, bias = (inputs[name].astype('f8') for name in inputs)
    mean = x.mean(1, keepdims=True)
    rstd = 1 / np.sqrt(((x-mean)**2).mean(1, keepdims=True) + 1e-5)
    normalized = (x-mean) * rstd
    scaled = grad * weight
    expected = (normalized * weight + bias,
                (scaled - scaled.mean(1, keepdims=True) - normalized *
                 (scaled * normalized).mean(1, keepdims=True)) * rstd,
                (grad * normalized).sum(0), grad.sum(0))
    target = Target.host()
    exe = Compiler().build(graph, backend=args.backend, schedule=Schedule(
        matrix_engine='sve', tile=(1, target.sve_bits // 32, 1), workspace_reuse=True))
    for actual, wanted in zip(exe(**inputs), expected):
        np.testing.assert_allclose(actual, wanted, rtol=1e-5, atol=1e-5)
    print('NORMALIZATION_TRAINING_PASS', args.backend)


if __name__ == '__main__': main()
