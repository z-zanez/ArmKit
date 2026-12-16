"""Parallel matrix branches followed by a dependent vector join."""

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
    a, b = input_tensor('a', (33, 29)), input_tensor('b', (29, 35))
    x, y = input_tensor('x', (33, 35)), input_tensor('y', (33, 35))
    rng = np.random.default_rng(72)
    av, bv, cv = [rng.standard_normal(shape).astype(np.float32)
                  for shape in (a.shape, b.shape, b.shape)]
    with NativePool(2, compiler=compiler) as pool:
        matrix = compiler.build(Kernel('staged_product', a @ b), backend=args.backend,
            schedule=Schedule(matrix_engine='sme', tile=(16, 32, 32)))
        join = compiler.build(Kernel('staged_join', (x + y) * .5), backend=args.backend,
            schedule=Schedule(matrix_engine='sve', tile=(1, pool.target.sve_bits // 16, 1)))
        left, right = matrix.prepare(a=av, b=bv), matrix.prepare(a=av, b=cv)
        final = join.prepare(x=left.outputs[0], y=right.outputs[0])
        plan = pool.prepare_stages([[left, right], [final]], policies=['dynamic', 'caller'])
        for _ in range(3):
            plan()
            reference = (av.astype(np.float64) @ bv.astype(np.float64) +
                         av.astype(np.float64) @ cv.astype(np.float64)) * .5
            np.testing.assert_allclose(final.outputs[0], reference, rtol=3e-5, atol=3e-6)
            av *= .5
        print('STAGED_GEMM_BRANCHES_PASS', args.backend)


if __name__ == '__main__': main()
