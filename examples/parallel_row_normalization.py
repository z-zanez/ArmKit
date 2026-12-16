"""Independent row tiles on persistent native workers, with disjoint outputs."""

import argparse
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.pool import NativePool
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    compiler, target = Compiler(), Target.host()
    values = np.random.default_rng(17).standard_normal((137, 129)).astype(np.float32)
    values[0] = 2
    output = np.empty_like(values)
    calls, compiled = [], {}
    for start in range(0, len(values), 32):
        tile = values[start:start + 32]
        if tile.shape not in compiled:
            x = input_tensor('x', tile.shape)
            mean = x.sum(1, keepdims=True) / tile.shape[1]
            centered = x - mean
            variance = (centered * centered).sum(1, keepdims=True) / tile.shape[1]
            compiled[tile.shape] = compiler.build(Kernel('parallel_normalization', centered / (variance + 1e-5).sqrt()),
                backend=args.backend, schedule=Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32 * 2, 1)))
        calls.append(compiled[tile.shape].prepare(x=tile, outputs=(output[start:start + 32],)))
    with NativePool(args.workers, compiler=compiler) as pool:
        original_workers = pool.workers
        for policy in ('static', 'dynamic'):
            pool.run(calls, policy=policy)
            centered = values - values.mean(1, keepdims=True)
            reference = centered / np.sqrt((centered * centered).mean(1, keepdims=True) + 1e-5)
            np.testing.assert_allclose(output, reference, rtol=3e-5, atol=3e-5)
            assert pool.workers == original_workers
        print('PARALLEL_NORMALIZATION_PASS', args.backend, 'workers=', pool.workers, 'tasks=', len(calls))


if __name__ == '__main__': main()
