"""Copy, run a source grid and copy results with automatic buffer dependencies."""

import argparse
import os

import numpy as np

from aks import AsyncRuntime, Buffer, arange, jit, load, program_id, store
from aks.pool import NativePool


def tiled(source: Buffer, destination: Buffer, block=8):
    index = program_id(0)*block + arange(block)
    values = load(source, index, mask=index < source.shape[0], other=0)
    store(destination, index, values*2, mask=index < destination.shape[0])
    return values.sum()


def exercise(function, runtime):
    source = np.arange(19, dtype='i4')
    staging, output, result = [np.zeros_like(source) for _ in range(3)]
    with function[3].prepare(staging, output) as call:
        for _ in range(2):
            runtime.copy(source, staging)
            runtime.submit(call)
            runtime.copy(output, result).wait(10)
            np.testing.assert_array_equal(result, source*2)
            np.testing.assert_array_equal(call.outputs, [source[:8].sum(), source[8:16].sum(), source[16:].sum()])
            source += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))[:4]
    if len(cpus) != 4: raise RuntimeError('the example needs four available CPUs')
    with NativePool(2, cpus=cpus[2:]) as pool, jit(tiled, backend=args.backend, pool=pool) as function, \
            AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1]) as runtime:
        exercise(function, runtime)
    print('SOURCE_GRID_ASYNC_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
