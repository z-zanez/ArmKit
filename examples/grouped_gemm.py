"""Different-shaped fused GEMMs share one native pool and one graph submission."""

import argparse
import json
from pathlib import Path

import numpy as np

from aks import CpuTopology, Kernel, KernelGroup, Schedule, input_tensor


def fixture():
    a, b = input_tensor('a', ('M', 'K')), input_tensor('b', ('K', 'N'))
    bias = input_tensor('bias', ('N',))
    expression = Kernel('fused_expert', (a @ b + bias).relu())
    group = KernelGroup('experts', (expression,)*3)
    rng = np.random.default_rng(1801)
    arrays = tuple(dict(a=rng.normal(size=(m, k)).astype('f4'),
                        b=rng.normal(size=(k, n)).astype('f4'),
                        bias=rng.normal(size=(n,)).astype('f4'))
                   for m, n, k in ((17, 33, 19), (33, 17, 7), (7, 33, 19)))
    arrays[2]['b'] = arrays[0]['b']
    serial = Schedule(matrix_engine='sme', pack_rhs=True)
    parallel = Schedule(matrix_engine='sme', pack_rhs=True, threads=2, task_rows=16, shared_packing=True)
    return group, arrays, (parallel, parallel, serial)


def main():
    from aks.pool import NativePool
    from aks.runtime import Compiler
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--measure', action='store_true', help='measure complete native graph replays')
    parser.add_argument('--tune', action='store_true', help='discover and measure whole-group schedules')
    parser.add_argument('--tuning-database', type=Path, help='explicit persistent group policy database; requires --tune')
    args = parser.parse_args()
    if args.tuning_database is not None and not args.tune:
        parser.error('--tuning-database requires --tune')
    compiler = Compiler()
    group, arrays, schedules = fixture()
    with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
        exe = compiler.build_group(group.bind(arrays), schedules=schedules, backend=args.backend, pool=pool)
        program = exe.prepare(arrays, policy='ready', buffer_checks='native', dispatch='native')
        for _ in range(3):
            arrays[0]['b'][...] += .125
            outputs = program()
            for result, values in zip(outputs, arrays):
                expected = np.maximum(values['a'].astype('f8') @ values['b'].astype('f8') + values['bias'], 0)
                np.testing.assert_allclose(result[0], expected, rtol=3e-5, atol=3e-5)
        print('GROUPED_GEMM_PASS', args.backend, len(outputs), exe.estimate.task_count)
        if args.measure:
            from aks.native_timing import NativeTimer
            timer = NativeTimer(compiler)
            elapsed = timer.measure(program, 20)
            for result, values in zip(program.outputs, arrays):
                expected = np.maximum(values['a'].astype('f8') @ values['b'].astype('f8') + values['bias'], 0)
                np.testing.assert_allclose(result[0], expected, rtol=3e-5, atol=3e-5)
            print(json.dumps(dict(backend=args.backend, policy='ready', repetitions=20,
                                  ns_per_graph=elapsed, timer=timer.evidence, performance_qualified=False)))
        if args.tune:
            from aks import plan_group_schedules, tune_group
            references = tuple((np.maximum(v['a'].astype('f8') @ v['b'].astype('f8') + v['bias'], 0),)
                               for v in arrays)
            plan = plan_group_schedules(group.bind(arrays), compiler=compiler, target=pool.target,
                                        workers=2, backend=args.backend, max_candidates=8)
            options = dict(compiler=compiler, pool=pool, reference=references,
                rtol=3e-5, atol=3e-5, rounds=8, repetitions=4,
                environment={'memory': 'default NumPy placement; development example only'})
            if args.tuning_database is None:
                result = tune_group(group, arrays, plan.configurations, **options)
            else:
                from aks import GroupTuningDatabase, tune_group_cached
                database = GroupTuningDatabase(args.tuning_database)
                first = tune_group_cached(group, arrays, plan.configurations, database=database, **options)
                del first
                result = tune_group_cached(group, arrays, plan.configurations, database=database, **options)
                assert result.reused
                print('GROUPED_GEMM_CACHE_PASS', result.cache_key, result.cache_digest)
            for actual, expected in zip(result(), references):
                np.testing.assert_allclose(actual[0], expected[0], rtol=3e-5, atol=3e-5)
            print('GROUPED_GEMM_TUNING_PASS', json.dumps(result.report, sort_keys=True))


if __name__ == '__main__': main()
