"""Explicit measured serial GEMM schedule selection on the current Arm target."""

import argparse
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from aks import Kernel, Target, fp32_gemm_candidates, input_tensor, tune, restore_tuning
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--restore', type=Path, help='Reuse a prior report without searching')
    parser.add_argument('--require-cache-hit', action='store_true')
    parser.add_argument('--seed', type=int, default=41)
    args = parser.parse_args()
    if args.restore and args.report:
        parser.error('--report and --restore are mutually exclusive')
    if args.require_cache_hit and not args.restore:
        parser.error('--require-cache-hit requires --restore')
    target = Target.host()
    rng = np.random.default_rng(args.seed)
    a, b = rng.uniform(-1, 1, (31, 47)).astype('f4'), rng.uniform(-1, 1, (47, 65)).astype('f4')
    kernel = Kernel('example_tuned_gemm', input_tensor('a', a.shape) @ input_tensor('b', b.shape))
    configs = fp32_gemm_candidates(target, backend=args.backend)
    options = dict(compiler=Compiler(), target=target, reference=(a.astype('f8') @ b.astype('f8'),),
                   rtol=1e-5, atol=1e-4, environment={'memory': 'caller-default-first-touch'})
    if args.restore:
        def restore():
            return restore_tuning(args.restore, kernel, {'a': a, 'b': b}, configs, **options)
        if args.require_cache_hit:
            run = subprocess.run
            def checked_run(command, *positional, **keywords):
                # Platform/NumPy discovery may spawn uname or a feature probe.
                # Compilation uses the current compiler's resolved executable.
                if isinstance(command, (tuple, list)) and command and str(command[0]) == options['compiler'].identity['compiler']:
                    raise AssertionError('unexpected compilation during cache restore')
                return run(command, *positional, **keywords)
            with patch('subprocess.run', side_effect=checked_run):
                result = restore()
        else:
            result = restore()
    else:
        result = tune(kernel, {'a': a, 'b': b}, configs, rounds=10, max_seconds=300, **options)
    if args.report: result.save(args.report)
    print('RESTORED_GEMM_PASS' if result.reused else 'TUNED_GEMM_PASS', args.backend, result.configuration.to_dict())


if __name__ == '__main__':
    main()
