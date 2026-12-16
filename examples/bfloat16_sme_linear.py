"""Explicit SME BF16 linear layer with FP32 bias/ReLU and prepared replay."""

import argparse
import json
import numpy as np

from aks import Kernel, Schedule, Target, bfloat16_dtype, input_tensor
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    target = Target.host()
    a = np.arange(19 * 14).reshape(19, 14)[:, ::-2] % 7 - 3
    a = np.asfortranarray(a.astype(bfloat16_dtype()))
    w = ((np.arange(7 * 35).reshape(7, 35) % 5) - 2).astype(bfloat16_dtype())
    bias = np.arange(35, dtype='f4') / 4
    x, y = input_tensor('a', a.shape, 'bf16'), input_tensor('w', w.shape, 'bf16')
    b = input_tensor('bias', bias.shape)
    kernel = Kernel('bfloat16_sme_linear', (x @ y + b).relu())
    schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard',
                        tile=(target.sme_bits // 32, target.sme_bits // 16, 32))
    exe = Compiler().build(kernel, backend=args.backend, schedule=schedule)
    call = exe.prepare(a=a, w=w, bias=bias)
    for _ in range(3):
        a[:] = a.astype('f4') - 1
        call()
        # These bounded integer operands make the independent FP32 reference exact.
        expected = np.maximum(a.astype('f4') @ w.astype('f4') + bias, 0)
        np.testing.assert_array_equal(call.outputs[0], expected)
    print('BFLOAT_SME_EXAMPLE_PASS', args.backend, json.dumps(dict(shape=[19, 35, 7],
        input_dtype='bf16', output_dtype='f32', bf16_mode='sme-standard', replays=3)))


if __name__ == '__main__': main()
