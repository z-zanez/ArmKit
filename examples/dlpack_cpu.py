"""Share CPU storage with a compiled operator and retain prepared-call leases."""

import argparse
import json

import numpy as np

from aks import DLPackRuntime, Kernel, Schedule, Target, input_tensor
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    compiler = Compiler()
    runtime = DLPackRuntime(compiler=compiler)
    values = np.arange(33 * 14, dtype='f4').reshape(33, 14)[:, ::2]
    x = input_tensor('x', values.shape, 'f32')
    executable = compiler.build(Kernel('dlpack_example', x * 2 + 1), backend=args.backend,
                                schedule=Schedule(matrix_engine='sve', tile=(2, Target.host().sve_bits // 32, 1)))
    tensor = runtime.from_dlpack(values, copy=False)
    output = np.empty(values.shape, 'f4')
    prepared = runtime.bind(executable).prepare(x=tensor, outputs=(runtime.from_buffer(output),))
    for offset in (0, 3, -1):
        values += offset
        result, = prepared()
        assert result.numpy().ctypes.data == output.ctypes.data
        np.testing.assert_array_equal(output, values * 2 + 1)
    assert tensor.numpy().ctypes.data == values.ctypes.data
    print('DLPACK_EXAMPLE_PASS', args.backend,
          json.dumps(dict(shape=list(values.shape), input_strides=list(tensor.strides),
                          input_zero_copy=True, output_zero_copy=True, replays=3)))


if __name__ == '__main__': main()
