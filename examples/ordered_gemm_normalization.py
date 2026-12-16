"""Replay dependent matrix/vector kernels with one native caller dispatch."""

import argparse
import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.pool import NativePool
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    compiler = Compiler()
    a, b = input_tensor('a', (17, 13)), input_tensor('b', (13, 19))
    x = input_tensor('x', (17, 19))
    rng = np.random.default_rng(19)
    av, bv = rng.standard_normal(a.shape).astype(np.float32), rng.standard_normal(b.shape).astype(np.float32)
    with NativePool(2, compiler=compiler) as pool:
        product = compiler.build(Kernel('sequence_product', a @ b), backend=args.backend,
            schedule=Schedule(matrix_engine='sme', tile=(16, 32, 32)))
        normalization = compiler.build(Kernel('sequence_normalization', x / (x.abs().max(1, keepdims=True) + 1)),
            backend=args.backend, schedule=Schedule(matrix_engine='sve', tile=(1, pool.target.sve_bits // 16, 1)))
        scratch = np.empty(max(product.workspace_bytes, normalization.workspace_bytes), np.uint8)
        first = product.prepare(a=av, b=bv, workspace=scratch)
        second = normalization.prepare(x=first.outputs[0], workspace=scratch)
        sequence = pool.prepare_sequence([first, second])
        for _ in range(3):
            sequence()
            reference = av.astype(np.float64) @ bv.astype(np.float64)
            reference /= np.max(np.abs(reference), axis=1, keepdims=True) + 1
            np.testing.assert_allclose(second.outputs[0], reference, rtol=2e-5, atol=2e-6)
            av *= .5
        print('ORDERED_GEMM_NORMALIZATION_PASS', args.backend, 'shared_workspace_bytes=', scratch.nbytes)


if __name__ == '__main__': main()
