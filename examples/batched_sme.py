"""Broadcast-batched SME GEMM and an FP32 bias/ReLU epilogue."""

import argparse

import numpy as np

from aks import DType, Schedule, Target, input_tensor, kernel


@kernel
def fused_batch(a, b, bias):
    return ((a @ b).cast('f32') + bias).relu()


def main():
    from aks.runtime import Compiler
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--dtype', choices=('f32', 'i8', 'f16', 'bf16'), default='f32')
    args = parser.parse_args()
    rng = np.random.default_rng(1709)
    arrays = {name: rng.integers(-4, 5, size=shape).astype(DType(args.dtype).numpy_name)
              for name, shape in (('a', (2, 1, 17, 19)), ('b', (1, 3, 19, 33)))}
    arrays['bias'] = rng.normal(size=(33,)).astype('f4')
    graph = fused_batch.trace(*(input_tensor(name, array.shape, 'f32' if name == 'bias' else args.dtype)
                               for name, array in arrays.items()))
    expected = np.maximum(arrays['a'].astype('f8') @ arrays['b'].astype('f8') + arrays['bias'], 0)
    target = Target.host()
    lanes = target.sme_bits // 32
    exe = Compiler().build(graph, backend=args.backend, schedule=Schedule(
        matrix_engine='sme', tile=(lanes, 2*lanes, 32),
        bf16_mode='sme-standard' if args.dtype == 'bf16' else 'strict'))
    np.testing.assert_allclose(exe(**arrays)[0], expected, rtol=1e-5, atol=1e-5)
    print('BATCHED_SME_EXPRESSION_PASS', args.backend, args.dtype)


if __name__ == '__main__': main()
