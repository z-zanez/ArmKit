"""Run on an Arm compute node: python examples/source_jit.py --backend llvm."""

import argparse
from pathlib import Path

import numpy as np

from aks import jit, kernel


@kernel
def normalize(x):
    return x / (x.abs().max(1, keepdims=True) + 0.125)


def projection(a, b, bias):
    return (a @ b + bias).relu()


def recurrence(x, steps):
    value = normalize(x)
    for i in range(steps):
        value = value * 0.5
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--export', type=Path, help='publish a new native bundle directory')
    args = parser.parse_args()
    matmul = jit(projection, backend=args.backend)
    a = np.arange(85, dtype='f4').reshape(17, 5)[:, ::-1] / 64
    b = np.arange(45, dtype='f4').reshape(5, 9) / 64
    bias = np.full((9,), -0.25, 'f4')
    compiled = matmul.compile(a, b, bias)
    output = np.empty((17, 9), 'f4')
    prepared = compiled.prepare(a, b, bias, outputs=output)
    for step in range(3):
        np.testing.assert_allclose(prepared(), np.maximum(a @ b + bias, 0), rtol=2e-5, atol=2e-5)
        a *= 0.5
    loop = jit(recurrence, backend=args.backend)
    steps = np.array(3, 'i4')
    np.testing.assert_allclose(loop(a, steps), a / (np.max(np.abs(a), axis=1, keepdims=True)+0.125)/8,
                               rtol=2e-5, atol=2e-5)
    print('engine:', compiled.schedule.matrix_engine)
    print('native inputs:', compiled.input_names)
    print('workspace bytes:', compiled.workspace_bytes)
    print('generated source characters:', len(compiled.get_kernel_source()))
    if args.export is not None:
        compiled.export(args.export)
        print('exported:', args.export)
    print('SOURCE_JIT_EXAMPLE_PASS', args.backend)


if __name__ == '__main__':
    main()
