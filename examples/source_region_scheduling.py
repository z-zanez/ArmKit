"""Annotate source control regions while keeping execution policies separate."""

import argparse
import numpy as np

from aks import RegionSchedule, Schedule, input_tensor, kernel, region
from aks.runtime import Compiler


@kernel
def heterogeneous_updates(x, y, count):
    tiny, bulk = x, y
    with region('tiny_loop'):
        for i in range(count):
            tiny = tiny * .5 + .125
    with region('bulk_loop'):
        for j in range(count):
            bulk = (bulk * .5 + .0625).relu()
    return tiny, bulk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    args = parser.parse_args()
    graph = heterogeneous_updates.trace(input_tensor('x', (3,)), input_tensor('y', (8193,)), input_tensor('count', (), 'i32'))
    policy = Schedule(matrix_engine='sve', tile=(1, 16, 1), regions=(
        RegionSchedule('tiny_loop', vectorize=False), RegionSchedule('bulk_loop', state_rotation=True)))
    executable = Compiler().build(graph, backend=args.backend, schedule=policy)
    inputs = dict(x=np.arange(3, dtype='f4'), y=(np.arange(8193, dtype='f4') % 31 - 15) / 32, count=np.array(7, 'i4'))
    expected = [inputs['x'].copy(), inputs['y'].copy()]
    for _ in range(7):
        expected = [expected[0] * np.float32(.5) + np.float32(.125),
                    np.maximum(expected[1] * np.float32(.5) + np.float32(.0625), np.float32(0))]
    for actual, wanted in zip(executable(**inputs), expected): np.testing.assert_array_equal(actual, wanted)
    print(executable.metadata['metadata']['region_plan'])
    print('SOURCE_REGION_EXAMPLE_PASS', args.backend)


if __name__ == '__main__': main()
