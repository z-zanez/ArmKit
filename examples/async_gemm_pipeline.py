"""Explicit two-lane, cross-NUMA copy/compute pipeline with page-bin reuse."""

import argparse
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path

import numpy as np

from aks import (AsyncRuntime, Kernel, MemoryTopology, NumaAllocator, NumaBufferPool,
                 Schedule, Target, input_tensor)
from aks.runtime import Compiler
from aks.pool import NativePool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--threads', type=int, default=1, help='Compute workers, excluding two service CPUs')
    parser.add_argument('--policy', choices=('caller', 'static', 'dynamic'), default='dynamic')
    parser.add_argument('--native-entry', action='store_true', help='Use managed native metadata and dispatch')
    args = parser.parse_args()
    nodes = MemoryTopology.host().nodes
    if args.threads < 1: parser.error('--threads must be positive')
    if args.native_entry and args.threads == 1:
        parser.error('--native-entry requires a multi-worker managed launch')
    required_cpus = 2 if args.threads == 1 else 2 + args.threads
    cpus = sorted(os.sched_getaffinity(0))[:required_cpus]
    if len(cpus) != required_cpus: raise RuntimeError('insufficient allocated CPUs for compute and service lanes')
    host_allocator = NumaAllocator(nodes[0].node, budget_bytes=16 * 1024 * 1024)
    stage_allocator = NumaAllocator(nodes[-1].node, budget_bytes=16 * 1024 * 1024)
    target = Target.host()
    a, b = input_tensor('a', (128, 64)), input_tensor('b', (64, 128))
    trace = []
    with ExitStack() as resources:
        compiler = Compiler()
        pool = (resources.enter_context(NativePool(args.threads, cpus=cpus[2:], compiler=compiler))
                if args.threads > 1 else None)
        executable = compiler.build(Kernel('async_pipeline_example', a @ b), backend=args.backend, pool=pool,
            schedule=Schedule(matrix_engine='sme', threads=args.threads, task_rows=32 if pool else 0,
                task_policy=args.policy, tile=(target.sme_bits // 32, target.sme_bits // 16, 32)))
        host = resources.enter_context(NumaBufferPool(host_allocator))
        stage = resources.enter_context(NumaBufferPool(stage_allocator))
        with AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1], max_pending=16) as runtime:
            for cycle in range(3):
                groups = []
                for group in range(3):
                    av, bv = host.zeros((128, 64)), host.zeros((64, 128))
                    av[:] = (np.arange(av.size).reshape(av.shape) % 13 - 6) / 16
                    bv[:] = (np.arange(bv.size).reshape(bv.shape) % 11 - 5) / 16
                    av += cycle + group
                    expected = av.astype(np.float64) @ bv.astype(np.float64)
                    sa, sb = stage.zeros(av.shape), stage.zeros(bv.shape)
                    out, result = stage.zeros((128, 128)), host.zeros((128, 128))
                    scratch = stage.zeros(executable.workspace_bytes, np.uint8)
                    if pool:
                        call = executable.prepare_launch(a=sa, b=sb, outputs=(out,), workspace=scratch,
                            buffer_checks='native' if args.native_entry else 'python',
                            dispatch='native' if args.native_entry else 'ctypes')
                    else:
                        call = executable.prepare(a=sa, b=sb, outputs=(out,), workspace=scratch)
                    groups.append((av, bv, sa, sb, out, result, call, expected))
                    del av, bv, sa, sb, out, scratch, call, result, expected
                events = []
                for index, group in enumerate(groups):
                    av, bv, sa, sb, out, result, call, expected = group
                    events.extend((runtime.copy(av, sa), runtime.copy(bv, sb)))
                    # Prefetch the next inputs before queuing the preceding
                    # writeback, so the single copy lane can overlap compute.
                    if index:
                        previous = groups[index - 1]
                        events.append(runtime.copy(previous[4], previous[5]))
                    events.append(runtime.submit(call))
                events.append(runtime.copy(groups[-1][4], groups[-1][5]))
                runtime.synchronize()
                for group in groups:
                    np.testing.assert_allclose(group[5], group[7], rtol=2e-5, atol=1e-5)
                trace.extend(event.record for event in events)
                del av, bv, sa, sb, out, result, call, expected, previous, group, groups, events
                gc.collect()
                if host.stats['live_bytes'] or stage.stats['live_bytes']:
                    raise RuntimeError('completed pipeline retained pooled buffers')
            summary = dict(backend=args.backend, source_node=nodes[0].node,
                           staging_node=nodes[-1].node, workers=runtime.workers,
                           compute_cpus=list(pool.cpus) if pool else [cpus[1]],
                           task_policy=args.policy, managed=pool is not None, native_entry=args.native_entry,
                           host_pool=host.stats, staging_pool=stage.stats, events=trace)
    if host_allocator.used_bytes or stage_allocator.used_bytes:
        raise RuntimeError('closed pipeline leaked NUMA allocations')
    if args.trace:
        with args.trace.open('x') as stream: json.dump(summary, stream, indent=2)
    print('ASYNC_GEMM_PIPELINE_PASS', args.backend, len(trace), 'events')


if __name__ == '__main__': main()
