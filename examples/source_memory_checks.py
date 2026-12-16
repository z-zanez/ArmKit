"""Check a source kernel's numerical result, external writes and input mutation."""

import argparse

import numpy as np

from aks import jit
from aks.testing import guarded_copy, guarded_empty


def projection(a, b, bias):
    return (a @ b + bias).relu()


def run(backend):
    a = guarded_copy((np.arange(17 * 66, dtype='f4') / 100).reshape(17, 66)[:, ::-2])
    b = guarded_copy((np.arange(33 * 19, dtype='f4') / 100).reshape(33, 19))
    bias = guarded_copy(np.full(19, -0.25, 'f4'))
    expected = np.maximum(a.array.astype('f8') @ b.array.astype('f8') + bias.array, 0)
    with jit(projection, backend=backend) as function:
        compiled = function.compile(a.array, b.array, bias.array)
        output = guarded_empty((17, 19), 'f4')
        workspace = guarded_empty(compiled.workspace_bytes, 'u1')
        with compiled.prepare(a.array, b.array, bias.array, outputs=output.array,
                              workspace=workspace.array) as call:
            for _ in range(2):
                result = call()
                np.testing.assert_allclose(result, expected, rtol=4e-5, atol=4e-5)
                for buffer in (a, b, bias): buffer.check(unchanged=True)
                output.check()
                workspace.check()
    print('SOURCE_MEMORY_CHECKS_PASS', backend, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    run(parser.parse_args().backend)
