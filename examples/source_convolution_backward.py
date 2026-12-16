"""Explicit grouped convolution gradients with prepared-call reuse."""
import argparse
import numpy as np
from aks import jit, nn


def gradients(images, weights, gradient):
    return nn.conv2d_backward(images, weights, gradient, padding=1, groups=2)


def exercise(function):
    rng = np.random.default_rng(61)
    images = rng.integers(-3,4,size=(1,4,4,5)).astype('f4')[:,:,:,::-1]
    weights = rng.integers(-3,4,size=(6,2,3,3)).astype('f4')
    gradient = rng.integers(-3,4,size=(1,6,4,5)).astype('f4')
    with function.prepare(images,weights,gradient) as call:
        for _ in range(2):
            dx,dw,db = np.zeros_like(images),np.zeros_like(weights),np.zeros(6,'f4')
            for n,o,h,w in np.ndindex(gradient.shape):
                term = gradient[n,o,h,w]
                db[o] += term
                for c,kh,kw in np.ndindex(weights.shape[1:]):
                    ih,iw = h+kh-1,w+kw-1
                    if 0 <= ih < images.shape[2] and 0 <= iw < images.shape[3]:
                        channel = (o//3)*2+c
                        dx[n,channel,ih,iw] += weights[o,c,kh,kw]*term
                        dw[o,c,kh,kw] += images[n,channel,ih,iw]*term
            for actual,expected in zip(call(),(dx,dw,db)):
                np.testing.assert_array_equal(actual,expected)
            gradient += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('c','llvm'),default='llvm')
    args = parser.parse_args()
    with jit(gradients,backend=args.backend) as function:
        exercise(function)
    print('SOURCE_CONVOLUTION_BACKWARD_PASS',args.backend,flush=True)


if __name__ == '__main__': main()
