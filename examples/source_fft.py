"""Batched real FFT, frequency-domain gain and inverse FFT in one source function."""
import argparse
import numpy as np
from aks import fft,jit


def spectral_filter(x,gain):
    real,imag = fft.rfft(x)
    return fft.irfft(real*gain,imag*gain,n=x.shape[-1])


def exercise(function):
    rng = np.random.default_rng(97)
    x = rng.normal(size=(3,15)).astype('f4')[:,::-1]
    gain = np.linspace(.25,1.25,8,dtype='f4')
    with function.prepare(x,gain) as call:
        for _ in range(2):
            wanted = np.fft.irfft(np.fft.rfft(x)*gain,n=15)
            np.testing.assert_allclose(call(),wanted,rtol=8e-5,atol=8e-5)
            x *= .5
            gain += .125


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('c','llvm'),default='llvm')
    args = parser.parse_args()
    with jit(spectral_filter,backend=args.backend) as function:
        exercise(function)
    print('SOURCE_FFT_PASS',args.backend,flush=True)


if __name__ == '__main__': main()
