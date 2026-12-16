"""Measure full versus bounded top-k, reuse a policy and export an AOT bundle."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, CpuTopology, Kernel, NativeBatchPolicy,
                 OperatorBundle, Target, TuningDatabase, export_bundle,
                 input_tensor, plan_schedules, tune_auto)
from aks.runtime import Compiler, file_hash


_CONFIRMATION_POLICY = ConfirmationPolicy(0, rounds=32)


def make_problem(shape=(7, 67), k=3, salt=0):
    if len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError('positive two-dimensional shape required')
    if type(k) is not int or not 1 <= k <= shape[1]: raise ValueError('k must be in 1..N')
    values = np.random.default_rng(439 + salt).integers(-16, 17, shape).astype('f4')
    indices = np.argsort(-values, axis=1, kind='stable')[:, :k].astype('i4')
    reference = (np.take_along_axis(values, indices, axis=1), indices)
    return Kernel('tuned_topk', input_tensor('x', ('B', 'N')).topk(k)), {'x': values}, reference


def replay(bundle, shape, k, result):
    _, inputs, _ = make_problem(shape, k, salt=2)
    with patch('aks.runtime.Compiler.__init__', side_effect=AssertionError('AOT constructed compiler')), \
         patch('subprocess.run', side_effect=AssertionError('AOT invoked toolchain')):
        exe = OperatorBundle(bundle).load()
        call = exe.prepare(**inputs)
        for salt in (2, 3):
            _, fresh, wanted = make_problem(shape, k, salt)
            inputs['x'][:] = fresh['x']
            for actual, expected in zip(call(), wanted): np.testing.assert_array_equal(actual, expected)
    record = dict(correct=True, fresh_process=True, compiler_disabled=True, changed_inputs=2,
                  schedule=exe.metadata['metadata']['schedule'], library=str(exe.library), sha256=file_hash(exe.library))
    with result.open('x', encoding='utf-8') as stream: json.dump(record, stream, indent=2)


def run(directory, backend, shape=(7, 67), k=3, blocks=(4, 16)):
    directory.mkdir(parents=True, exist_ok=False)
    compiler, target = Compiler(cache_dir=directory / 'kernels'), Target.host()
    graph, inputs, reference = make_problem(shape, k)
    plan = plan_schedules(graph.bind(inputs), compiler=compiler, target=target,
                          backend=backend, selection_blocks=blocks)
    with (directory / 'plan.json').open('x', encoding='utf-8') as stream: json.dump(plan.report, stream, indent=2)
    variants = []
    for index, config in enumerate(plan.configurations):
        exe = compiler.build(graph.bind(inputs), schedule=config.schedule, backend=backend, target=target)
        text = directory / f'{index}.text.bin'
        subprocess.run([str(Path(compiler.identity['compiler']).with_name('llvm-objcopy')),
                        '--only-section=.text', '-O', 'binary', str(exe.library), str(text)], check=True)
        variants.append(dict(configuration=config.to_dict(), library=str(exe.library),
            sha256=file_hash(exe.library), text_sha256=file_hash(text), workspace_bytes=exe.workspace_bytes))
    if not variants: raise ValueError('no eligible top-k configurations')
    if len({v['text_sha256'] for v in variants}) != len(variants):
        raise RuntimeError('equivalent binary candidates: stop before repeated timing')
    scratch = np.full(max(v['workspace_bytes'] for v in variants) + 128, 165, 'u1')
    backing = [np.full(ref.size + 32, 37, ref.dtype) for ref in reference]
    outputs = tuple(a[16:-16].reshape(ref.shape) for a, ref in zip(backing, reference))
    options = dict(compiler=compiler, target=target, backend=backend, selection_blocks=blocks,
        database=TuningDatabase(directory / 'policies.sqlite3'), rtol=0, atol=0,
        environment={'memory': 'caller-NumPy-first-touch-after-pinning'},
        outputs=outputs, workspace=scratch[64:-64], workspace_limit=scratch.nbytes - 128,
        objective='native', rounds=8, repetitions=1, warmups=2,
        max_candidates=len(variants), max_seconds=300, policy=_CONFIRMATION_POLICY,
        batch_policy=NativeBatchPolicy(min_duration_ns=1000000, max_repetitions=128))
    selected = tune_auto(graph, inputs, reference=reference, **options)
    if selected.reused: raise AssertionError('initial search unexpectedly reused')
    if any(r['status'] != 'measured' for r in selected.report['candidates']):
        raise AssertionError('candidate search did not complete')
    selected.save(directory / 'search.json')
    _, fresh, wanted = make_problem(shape, k, salt=1)
    with patch('aks.tuning_database.tune', side_effect=AssertionError('cache hit repeated search')), \
         patch('subprocess.run', side_effect=AssertionError('cache hit compiled')):
        restored = tune_auto(graph, fresh, reference=wanted, **options)
        for actual, expected in zip(restored.call(), wanted): np.testing.assert_array_equal(actual, expected)
    if not restored.reused or restored.cache_key != selected.cache_key or restored.report != selected.report:
        raise AssertionError('policy restoration changed selection')
    for storage in backing:
        np.testing.assert_array_equal(storage[:16], 37)
        np.testing.assert_array_equal(storage[-16:], 37)
    np.testing.assert_array_equal(scratch[:64], 165)
    np.testing.assert_array_equal(scratch[-64:], 165)
    export_bundle(restored.call.executable, directory / 'bundle')
    subprocess.run([sys.executable, '-m', 'examples.tuned_topk', '--replay', str(directory / 'bundle'),
        '--shape', *map(str, shape), '--k', str(k), '--result', str(directory / 'aot.json')], check=True)
    record = dict(backend=backend, shape=list(shape), k=k, blocks=list(blocks), variants=variants,
                  cache_hit=restored.reused, cache_key=selected.cache_key, selected=selected.configuration.to_dict(),
                  guards=True, correct=True, release_accepted=False)
    with (directory / 'results.json').open('x', encoding='utf-8') as stream: json.dump(record, stream, indent=2)
    print('TOPK_SELECTION_PASS', backend, len(variants), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--backend', choices=('llvm', 'c'), default='llvm')
    parser.add_argument('--shape', nargs=2, type=int, default=(7, 67))
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--blocks', nargs='+', type=int, default=(4, 16))
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--result', type=Path)
    args = parser.parse_args()
    if args.replay:
        if not args.result: parser.error('replay requires --result')
        replay(args.replay, tuple(args.shape), args.k, args.result)
    else:
        if not args.directory: parser.error('--directory required')
        previous = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, CpuTopology.host().select(1, policy='compact'))
            run(args.directory, args.backend, tuple(args.shape), args.k, tuple(args.blocks))
        finally:
            os.sched_setaffinity(0, previous)


if __name__ == '__main__': main()
