"""Solve a factored positive-definite system with two composable substitutions."""
import argparse
import numpy as np
from aks import jit,linalg


def factored_solve(factor,right):
    intermediate = linalg.solve_triangular(factor,right)
    return linalg.solve_triangular(factor,intermediate,transpose=True)


def exercise(function):
    factor = np.array([[2,0,0,0],[.5,2,0,0],[-.25,.5,3,0],[.25,0,-.5,2]],'f4')
    right = np.arange(12,dtype='f4').reshape(4,3)[:,::-1]
    matrix = factor.astype('f8')@factor.astype('f8').T
    with function.prepare(factor,right) as call:
        for _ in range(2):
            np.testing.assert_allclose(call(),np.linalg.solve(matrix,right.astype('f8')),rtol=3e-6,atol=3e-6)
            right += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('c','llvm'),default='llvm')
    args = parser.parse_args()
    with jit(factored_solve,backend=args.backend) as function:
        exercise(function)
    print('SOURCE_TRIANGULAR_SOLVE_PASS',args.backend,flush=True)


if __name__ == '__main__': main()
