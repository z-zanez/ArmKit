"""Ordinary source stencil expressions with explicit accumulation precision."""
import argparse
import numpy as np
from aks import DType, jit


def laplace2d(a, accumulation='f32'):
    v = a.cast(accumulation)
    return ((v[:-2, 1:-1] + v[2:, 1:-1]) +
            (v[1:-1, :-2] + v[1:-1, 2:])) - v[1:-1, 1:-1] * 4


def box_sum2d(a, accumulation='f32'):
    v = a.cast(accumulation)
    top = (v[:-2, :-2] + v[:-2, 1:-1]) + v[:-2, 2:]
    middle = (v[1:-1, :-2] + v[1:-1, 1:-1]) + v[1:-1, 2:]
    bottom = (v[2:, :-2] + v[2:, 1:-1]) + v[2:, 2:]
    return (top + middle) + bottom


def reference(a, accumulation, dense=False):
    v = a.astype(DType(accumulation).numpy_name)
    if dense:
        top = (v[:-2, :-2] + v[:-2, 1:-1]) + v[:-2, 2:]
        middle = (v[1:-1, :-2] + v[1:-1, 1:-1]) + v[1:-1, 2:]
        bottom = (v[2:, :-2] + v[2:, 1:-1]) + v[2:, 2:]
        return (top + middle) + bottom
    return ((v[:-2, 1:-1] + v[2:, 1:-1]) +
            (v[1:-1, :-2] + v[1:-1, 2:])) - v[1:-1, 1:-1] * 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dtype', choices=('f64', 'f32', 'f16', 'bf16', 'i8'), default='f32')
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    accumulation = 'i32' if args.dtype == 'i8' else ('f64' if args.dtype == 'f64' else 'f32')
    rng = np.random.default_rng(817)
    data = rng.integers(-8, 9, size=(130, 259)).astype(DType(args.dtype).numpy_name)
    for dense, expression in ((False, laplace2d), (True, box_sum2d)):
        with jit(expression, backend=args.backend) as function:
            compiled = function.compile(data, accumulation)
            with compiled.prepare(data, accumulation) as call:
                np.testing.assert_array_equal(call(), reference(data, accumulation, dense))
            print(expression.__name__, [s.matrix_engine for s in compiled.stage_schedules],
                  'workspace_bytes=', compiled.workspace_bytes)
    print('SOURCE_STENCIL_PASS', args.dtype, args.backend)


if __name__ == '__main__':
    main()
