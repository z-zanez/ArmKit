"""Build once, then load a fused operator without consulting the compiler cache.

Run build and run in separate processes to exercise reusable deployment.
Use an allocated compute job on Linux; compile via the verified Arm toolchain.
"""

import argparse
from pathlib import Path

import numpy as np

from aks import Kernel, OperatorBundle, Schedule, Target, export_bundle, input_tensor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('build', 'run'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.mode == 'build':
        from aks.pool import NativePool
        from aks.runtime import Compiler
        target = Target.host()
        rows = target.sme_bits // 32
        a, b = input_tensor('a', (97, 63)), input_tensor('b', (63, 129))
        bias = input_tensor('bias', (129,))
        kernel = Kernel('matmul_bias_relu', (a @ b + bias).relu())
        schedule = Schedule(matrix_engine='sme', threads=args.workers, tile=(rows, rows * 4, 32))
        compiler = Compiler()
        if args.workers == 1:
            export_bundle(compiler.build(kernel, schedule=schedule, backend=args.backend), args.directory)
        else:
            with NativePool(args.workers, compiler=compiler) as pool:
                export_bundle(compiler.build(kernel, schedule=schedule, backend=args.backend, pool=pool), args.directory)
        print('BUNDLE_EXPORTED', args.directory)
    else:
        bundle = OperatorBundle(args.directory)
        generator = np.random.default_rng(2718)
        a = generator.normal(size=(97, 63)).astype(np.float32)
        b = generator.normal(size=(63, 129)).astype(np.float32)
        bias = generator.normal(size=129).astype(np.float32)
        out = np.empty((97, 129), np.float32)
        reference = np.maximum(a.astype(np.float64) @ b.astype(np.float64) + bias, 0)
        if bundle.manifest['kind'] == 'parallel':
            with bundle.create_pool() as pool:
                run = bundle.load(pool=pool).prepare_launch(a=a, b=b, bias=bias, outputs=(out,))
                run()
        else:
            bundle.load()(a=a, b=b, bias=bias, outputs=(out,))
        np.testing.assert_allclose(out, reference, atol=2e-5, rtol=2e-5)
        print('BUNDLE_DEPLOYMENT_PASS', bundle.manifest['kind'])


if __name__ == '__main__': main()
