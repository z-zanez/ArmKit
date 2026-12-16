"""Select FP32 vector/matrix dataflows, reuse a checked policy and export AOT."""

import argparse
import json
from pathlib import Path

import numpy as np

from aks import (ConfirmationPolicy, Kernel, NativeBatchPolicy, PreflightPolicy,
                 TuningDatabase, export_bundle, fp32_gemm_candidates, input_tensor,
                 tune_cached)


def configurations(target, backend='llvm', *, include_streaming=False):
    if type(include_streaming) is not bool:
        raise ValueError('include_streaming must be a boolean')
    result = fp32_gemm_candidates(target, backend=backend, sme_tiles=((1,4),(2,2)),
                                 rhs_packings=(False,True), za_packings=(False,True),
                                 streaming_packings=(False,True) if include_streaming else (False,))
    if not result:
        raise NotImplementedError('FP32 SVE or SME target required')
    return result


def make_problem(shape, salt=0):
    if (len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape)
            or shape[2] > 1 << 20):
        raise ValueError('positive M/N/K with K <= 2**20 required')
    m, n, k = shape
    # Binary-rational products and all partial sums are exactly FP32-representable.
    a = (((np.arange(m*k).reshape(m,k) + salt) % 9 - 4) / 8).astype('f4')
    b = (((np.arange(k*n).reshape(k,n) + 2*salt) % 7 - 3) / 8).astype('f4')
    kernel = Kernel('selected_fp32_gemm', input_tensor('a', a.shape) @ input_tensor('b', b.shape))
    return kernel, dict(a=a, b=b), (a.astype('f8') @ b.astype('f8'),)


def tuning_options(compiler, target, outputs, workspace, *, max_candidates=10):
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
    parser.add_argument('--shape', nargs=3, type=int, default=(192,320,224))
    parser.add_argument('--backend', choices=('llvm','c'), default='llvm')
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--include-streaming', action='store_true',
                        help='include coalesced ZA packing and compute candidates')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, CpuTopology.host().select(1, policy='compact'))
    compiler, target = Compiler(cache_dir=args.directory/'kernels'), Target.host()
    kernel, inputs, reference = make_problem(tuple(args.shape))
    configs = configurations(target, args.backend, include_streaming=args.include_streaming)
    capacity = max(compiler.inspect(kernel, schedule=c.schedule, backend=c.backend,
                                   target=target).workspace_bytes for c in configs)
    outputs, workspace = (np.empty(reference[0].shape, 'f4'),), np.empty(capacity, 'u1')
    result = tune_cached(kernel, inputs, configs,
        database=TuningDatabase(args.directory/'policies.sqlite3'), reference=reference,
        **tuning_options(compiler, target, outputs, workspace, max_candidates=max(10,len(configs))))
    print(json.dumps(dict(configuration=result.configuration.to_dict(), reused=result.reused)))
    bundle = args.directory/('bundle-'+result.cache_key)
    if not bundle.exists(): export_bundle(result.call.executable, bundle)
    np.testing.assert_array_equal(result.call()[0], reference[0])
    print(bundle)


if __name__ == '__main__': main()
