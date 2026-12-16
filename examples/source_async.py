"""Copy inputs, submit a composed source function, and copy its result."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from aks import AsyncRuntime, jit
from aks.pool import NativePool
from aks.trace import async_trace


def projection(x, weight, bias):
    return ((x + 1) @ weight + bias).relu()


def exercise(function, runtime):
    events = []
    source = np.arange(35, dtype='f4').reshape(5, 7) / 8
    staging = np.zeros_like(source)
    weight = np.arange(21, dtype='f4').reshape(7, 3) / 16
    bias = np.ones(3, 'f4')
    result = np.empty((5, 3), 'f4')
    with function.prepare(staging, weight, bias) as call:
        for _ in range(2):
            copied = runtime.copy(source, staging)
            computed = runtime.submit(call)
            completed = runtime.copy(call.outputs, result)
            completed.wait(30)
            events.extend((copied, computed, completed))
            np.testing.assert_allclose(result, np.maximum((source+1) @ weight+bias, 0), rtol=3e-5, atol=3e-5)
            source += 1
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--trace', type=Path, help='new Chrome Trace JSON output')
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))[:4]
    if len(cpus) != 4: raise RuntimeError('the example needs four available CPUs')
    with NativePool(2, cpus=cpus[2:]) as pool, jit(projection, backend=args.backend, pool=pool) as function, \
            AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1]) as runtime:
        events = exercise(function, runtime)
        if args.trace:
            with args.trace.open('x', encoding='utf-8') as stream:
                json.dump(async_trace(events), stream, indent=2)
    print('SOURCE_ASYNC_PASS', args.backend, flush=True)


if __name__ == '__main__': main()
