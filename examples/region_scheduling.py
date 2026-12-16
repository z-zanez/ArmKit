"""Use different lowering policies inside one compiled control-flow program."""

import argparse
import numpy as np

from aks import Kernel, RegionSchedule, Schedule, for_loop, input_tensor
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('c', 'llvm'), default='llvm')
    args = parser.parse_args()
    x, y = input_tensor('x', (3,)), input_tensor('y', (8193,))
    count = input_tensor('count', (), 'i32')
    small = for_loop(count, x, lambda i, a: a * .5 + .125, name='small_state')
    large = for_loop(count, y, lambda i, a: a * .5 + .125, name='large_state')
    graph = Kernel('regional_updates', (small, large))
    policy = Schedule(matrix_engine='sve', tile=(1, 16, 1), regions=(
        RegionSchedule('small_state', vectorize=False, state_rotation=False),
        RegionSchedule('large_state', vectorize=True, state_rotation=True)))
    executable = Compiler().build(graph, backend=args.backend, schedule=policy)
    inputs = dict(x=np.arange(3, dtype='f4'), y=np.arange(8193, dtype='f4') / 8192, count=np.array(7, 'i4'))
    expected = [inputs['x'].copy(), inputs['y'].copy()]
    for _ in range(7): expected = [a * np.float32(.5) + np.float32(.125) for a in expected]
    for actual, wanted in zip(executable(**inputs), expected): np.testing.assert_array_equal(actual, wanted)
    print(executable.metadata['metadata']['region_plan'])
    print('REGION_EXAMPLE_PASS', args.backend)


if __name__ == '__main__': main()
