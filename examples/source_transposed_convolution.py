"""A grouped upsampling layer with bias and activation in one source function."""
import argparse
import numpy as np
from aks import jit, nn


def decoder(x,weight,bias):
    return nn.conv_transpose2d(x,weight,bias,stride=2,padding=1,output_padding=1,groups=2).relu()


def exercise(function):
    rng = np.random.default_rng(91)
    x = rng.integers(-3,4,size=(1,4,3,4)).astype('f4')[...,::-1]
    weight = rng.integers(-3,4,size=(4,2,3,3)).astype('f4')
    bias = rng.integers(-3,4,size=4).astype('f4')
    with function.prepare(x,weight,bias) as call:
        for _ in range(2):
            expected = np.zeros((1,4,6,8),'f4')
            for n,c,h,w in np.ndindex(x.shape):
                for o,kh,kw in np.ndindex(weight.shape[1:]):
                    oh,ow = h*2+kh-1,w*2+kw-1
                    if 0 <= oh < 6 and 0 <= ow < 8:
                        expected[n,(c//2)*2+o,oh,ow] += x[n,c,h,w]*weight[c,o,kh,kw]
            expected += bias.reshape(1,4,1,1)
            np.testing.assert_array_equal(call(),expected.clip(0))
            x += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('c','llvm'),default='llvm')
    args = parser.parse_args()
    with jit(decoder,backend=args.backend) as function:
        exercise(function)
    print('SOURCE_TRANSPOSED_CONVOLUTION_PASS',args.backend,flush=True)


if __name__ == '__main__': main()
