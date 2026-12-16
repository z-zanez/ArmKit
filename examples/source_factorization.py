"""Compose reduced Householder QR and triangular substitution for least squares."""
import argparse
import numpy as np
from aks import jit,linalg


def least_squares(a,b):
    q,r = linalg.qr(a)
    return linalg.solve_triangular(r,q.T@b,upper=True)


def exercise(function):
    rng = np.random.default_rng(813)
    a = rng.normal(size=(5,3)).astype('f4')
    b = rng.normal(size=(5,2)).astype('f4')[:,::-1]
    with function.prepare(a,b) as call:
        for _ in range(2):
            expected = np.linalg.lstsq(a.astype('f8'),b.astype('f8'),rcond=None)[0]
            np.testing.assert_allclose(call(),expected,rtol=8e-5,atol=8e-5)
            b += .25


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('c','llvm'),default='llvm')
    args = parser.parse_args()
    with jit(least_squares,backend=args.backend) as function: exercise(function)
    print('SOURCE_FACTORIZATION_PASS',args.backend,flush=True)


if __name__ == '__main__': main()
