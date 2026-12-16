"""Select halfword dataflows, cache a checked policy and export its executable."""

import argparse
import json
from pathlib import Path

import numpy as np

from aks import (ConfirmationPolicy, Kernel, NativeBatchPolicy, PreflightPolicy,
                 TuningDatabase, bfloat16_dtype, export_bundle, input_tensor,
                 packed_gemm_candidates, schedule_candidates, tune_cached)


def configurations(target, backend='llvm', *, za_export_rows=(1,)):
    base = packed_gemm_candidates(target, 'bf16', backend=backend,
                                  bf16_mode='sme-standard', za_tiles=(4,), za_export_rows=za_export_rows)
    if not base:
        raise NotImplementedError('BF16 SME target required')
    lanes = target.sme_bits // 32
    return schedule_candidates(base, axes={
        'tile': ((2 * lanes, 2 * lanes, 32),), 'panel_columns': (8 * lanes,),
        'direct_rhs': (False, True), 'za_pack': (False, True)})


def make_problem(shape, salt=0):
    m, n, k = shape
    if any(type(v) is not int or v <= 0 for v in shape):
        raise ValueError('positive M/N/K required')
    if k > 1 << 20:
        raise ValueError('example exact-reference contract requires K <= 2**20')
    dtype = bfloat16_dtype()
    # Small binary rationals make this example's FP64 reference exact under
    # both standard-BF16 pair accumulation and ordinary FP32 accumulation.
    a = (((np.arange(m * k).reshape(m, k) + salt) % 9 - 4) / 8).astype(dtype)
    b = (((np.arange(k * n).reshape(k, n) + 2 * salt) % 7 - 3) / 8).astype(dtype)
    kernel = Kernel('selected_bf16_gemm', input_tensor('a', a.shape, 'bf16') @ input_tensor('b', b.shape, 'bf16'))
    return kernel, {'a': a, 'b': b}, (a.astype('f8') @ b.astype('f8'),)


def tuning_options(compiler, target, outputs, workspace, *, max_candidates=4):
    return dict(compiler=compiler, target=target, outputs=outputs, workspace=workspace,
                workspace_limit=workspace.nbytes, rtol=0, atol=0,
                environment={'memory': 'caller-NumPy-first-touch-after-pinning'},
                objective='native', rounds=24, repetitions=1, warmups=3,
                max_candidates=max_candidates, max_seconds=600, preflight=PreflightPolicy(),
                policy=ConfirmationPolicy(0, rounds=32),
                batch_policy=NativeBatchPolicy(min_duration_ns=1000000, max_repetitions=512))


def main():
    from aks import CpuTopology, Target
    from aks.runtime import Compiler
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shape', nargs=3, type=int, default=(192, 512, 256))
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--za-export-rows', nargs='+', type=int, choices=(1, 2, 4), default=(1,))
    parser.add_argument('--directory', required=True, type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, CpuTopology.host().select(1, policy='compact'))
    compiler, target = Compiler(cache_dir=args.directory / 'kernels'), Target.host()
    kernel, inputs, reference = make_problem(tuple(args.shape))
    configs = configurations(target, args.backend, za_export_rows=args.za_export_rows)
    capacity = max(compiler.inspect(kernel, schedule=c.schedule, backend=c.backend,
                                   target=target).workspace_bytes for c in configs)
    outputs, workspace = (np.empty(reference[0].shape, 'f4'),), np.empty(capacity, 'u1')
    result = tune_cached(kernel, inputs, configs,
        database=TuningDatabase(args.directory / 'policies.sqlite3'), reference=reference,
        **tuning_options(compiler, target, outputs, workspace, max_candidates=len(configs)))
    print(json.dumps(dict(configuration=result.configuration.to_dict(), reused=result.reused)))
    # Export is exclusive: choose a new directory for a different experiment.
    bundle = args.directory / ('bundle-' + result.cache_key)
    if not bundle.exists(): export_bundle(result.call.executable, bundle)
    result.call()
    np.testing.assert_array_equal(outputs[0], reference[0])
    print(bundle)


if __name__ == '__main__': main()
