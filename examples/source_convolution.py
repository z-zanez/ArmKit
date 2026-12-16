"""Grouped image projection through windows, matrix products and a fused ReLU."""
import argparse
import numpy as np
from aks import jit, nn


def grouped_projection(images, weights, bias):
    return nn.conv2d(images, weights, bias, padding=1, groups=2).relu()


def exercise(function):
    rng = np.random.default_rng(57)
    images = rng.integers(-3,4,size=(1,4,5,6)).astype('f4')[:,:,:,::-1]
    weights = rng.integers(-3,4,size=(6,2,3,3)).astype('f4')
    bias = rng.integers(-3,4,size=(6,)).astype('f4')
    with function.prepare(images,weights,bias) as call:
        for _ in range(2):
            padded = np.pad(images,((0,0),(0,0),(1,1),(1,1)))
            wanted = np.broadcast_to(bias.reshape(1,6,1,1),(1,6,5,6)).copy()
            for output in range(6):
                group = output//3
                for channel in range(2):
                    for kh in range(3):
                        for kw in range(3):
                            wanted[:,output] += padded[:,group*2+channel,kh:kh+5,kw:kw+6]*weights[output,channel,kh,kw]
            np.testing.assert_array_equal(call(),np.maximum(wanted,0))
            images += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('c','llvm'),default='llvm')
    args = parser.parse_args()
    with jit(grouped_projection,backend=args.backend) as function:
        exercise(function)
    print('SOURCE_CONVOLUTION_PASS',args.backend,flush=True)


if __name__ == '__main__': main()
