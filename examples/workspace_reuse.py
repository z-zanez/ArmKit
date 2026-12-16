"""Compose prefix computations and reuse nonoverlapping scratch lifetimes."""

import argparse
from dataclasses import replace
import json

import numpy as np

from aks import Schedule, Target, input_tensor, kernel
from aks.runtime import Compiler


@kernel
def prefix_filter(x):
    first = x.cumsum(1)
    second = (first * .5).cumsum(1)
    return (second * .125).cumsum(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    values = (np.arange(7 * 33, dtype='f4').reshape(7, 33) % 11) / 16
    graph = prefix_filter.trace(input_tensor('x', values.shape))
    target, compiler = Target.host(), Compiler()
    schedule = Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1))
    plain = compiler.build(graph, backend=args.backend, schedule=schedule)
    compact = compiler.build(graph, backend=args.backend, schedule=replace(schedule, workspace_reuse=True))
    expected = np.cumsum(np.cumsum(np.cumsum(values, axis=1) * .5, axis=1) * .125, axis=1)
    np.testing.assert_array_equal(plain(x=values)[0], expected)
    np.testing.assert_array_equal(compact(x=values)[0], expected)
    assert compact.workspace_bytes < plain.workspace_bytes
    print('WORKSPACE_REUSE_EXAMPLE_PASS', args.backend, json.dumps(dict(shape=list(values.shape),
        original_bytes=plain.workspace_bytes, allocated_bytes=compact.workspace_bytes)))


if __name__ == '__main__': main()
