"""BF16 storage, FP32 RMS normalization, and rounded BF16 output on SVE."""

import argparse
import json
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, bfloat16_dtype
from aks.bfloat16 import as_bfloat16
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    target = Target.host()
    x = input_tensor('x', (33, 67), 'bf16')
    wide = x.cast('f32')
    rms = ((wide * wide).sum(1, keepdims=True) / 67 + 1e-5).sqrt()
    kernel = Kernel('bfloat16_normalization', (wide / rms).cast('bf16'))
    rng = np.random.default_rng(926)
    source = as_bfloat16(rng.normal(size=(33, 134)))[:, ::2]
    exe = Compiler().build(kernel, backend=args.backend,
        schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 16, 1)))
    prepared = exe.prepare(x=source)
    for _ in range(3):
        actual = prepared()[0]
        expected = kernel.interpret(x=source)[0]
        assert actual.dtype == bfloat16_dtype()
        np.testing.assert_array_equal(actual.view('u2'), expected.view('u2'))
        source[:] = as_bfloat16(source.astype('f4') + .125)
    print('BFLOAT_EXAMPLE_PASS', args.backend, json.dumps(dict(shape=list(source.shape),
          dtype='bf16', accumulation='f32', replays=3)))


if __name__ == '__main__': main()
