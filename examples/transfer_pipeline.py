"""Compiler-prepared staging with atomic submission and explicit lookahead."""

import argparse
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path

import numpy as np

from aks import AsyncRuntime, Kernel, MemoryTopology, NumaAllocator, NumaBufferPool, Schedule, Target, input_tensor
from aks.pool import NativePool
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--policy', choices=('caller', 'static', 'dynamic'), default='dynamic')
    parser.add_argument('--trace', type=Path)
    args = parser.parse_args()
    if args.threads < 1: parser.error('--threads must be positive')
    needed = 2 if args.threads == 1 else 2 + args.threads
    cpus = sorted(os.sched_getaffinity(0))[:needed]
    if len(cpus) != needed: raise RuntimeError('insufficient allocated compute/service CPUs')
    nodes, target = MemoryTopology.host().nodes, Target.host()
    trace = []
    with ExitStack() as resources:
        compiler = Compiler()
        pool = (resources.enter_context(NativePool(args.threads, cpus=cpus[2:], compiler=compiler))
                if args.threads > 1 else None)
        host = resources.enter_context(NumaBufferPool(NumaAllocator(nodes[0].node, budget_bytes=16 * 1024 * 1024)))
        stage = resources.enter_context(NumaBufferPool(NumaAllocator(nodes[-1].node, budget_bytes=16 * 1024 * 1024)))
        a, b = input_tensor('a', (128, 64)), input_tensor('b', (64, 128))
        executable = compiler.build(Kernel('transfer_pipeline_example', a @ b), backend=args.backend, pool=pool,
            schedule=Schedule(matrix_engine='sme', threads=args.threads, task_policy=args.policy,
                task_rows=32 if pool else 0, tile=(target.sme_bits // 32, target.sme_bits // 16, 32)))
        runtime = resources.enter_context(AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1], max_pending=16))
        for cycle in range(3):
            plans, references = [], []
            for group in range(3):
                av, bv, result = host.zeros((128, 64)), host.zeros((64, 128)), host.zeros((128, 128))
                av[:] = (np.arange(av.size).reshape(av.shape) % 13 - 6) / 16 + cycle + group
                bv[:] = (np.arange(bv.size).reshape(bv.shape) % 11 - 5) / 16
                options = dict(buffer_checks='native', dispatch='native') if pool else {}
                plans.append(executable.prepare_transfer(stage, a=av, b=bv, outputs=(result,), **options))
                references.append(av.astype(np.float64) @ bv.astype(np.float64))
            run = runtime.submit_transfers(plans, pipeline=True)
            run.wait()
            if not run.pipelined: raise RuntimeError('independent groups did not select lookahead')
            for plan, reference in zip(plans, references):
                np.testing.assert_allclose(plan.outputs[0], reference, rtol=2e-5, atol=1e-5)
            trace.extend(dict(row, group=cycle * 3 + row['group']) for row in run.records)
            del plans, plan, av, bv, result
            gc.collect()
            if host.stats['live_bytes'] or stage.stats['live_bytes']:
                raise RuntimeError('completed transfer retained pooled buffers')
        summary = dict(backend=args.backend, threads=args.threads, policy=args.policy,
            source_node=nodes[0].node, staging_node=nodes[-1].node, service_workers=runtime.workers,
            compute_cpus=list(pool.cpus) if pool else [cpus[1]], host_pool=host.stats,
            staging_pool=stage.stats, events=trace)
    if host.allocator.used_bytes or stage.allocator.used_bytes: raise RuntimeError('closed plan leaked pages')
    if args.trace:
        with args.trace.open('x') as stream: json.dump(summary, stream, indent=2)
    print('TRANSFER_PIPELINE_PASS', args.backend, args.threads, args.policy, len(trace), 'events')


if __name__ == '__main__': main()
