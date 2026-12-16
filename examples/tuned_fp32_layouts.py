"""Tune fused, strided FP32 GEMM and deploy the selected serial/shared dataflow."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import numpy.testing

from aks import (CpuTopology, Kernel, OperatorBundle, Schedule, Target, TuningConfig,
                 TuningDatabase, export_bundle, fp32_gemm_candidates, input_tensor,
                 tune_cached)
from aks.runtime import Compiler
from aks.tuning import load_tuning_report
from examples.tuned_fp32 import configurations as serial_configurations
from examples.tuned_fp32 import make_problem as plain_problem, tuning_options


def configurations(target, backend='llvm', *, threads=1, preparation_splits=(1,)):
    if type(threads) is not int or threads < 1:
        raise ValueError('threads must be a positive integer')
    from aks.tuning import _preparation_split_choices
    preparation_splits = _preparation_split_choices(preparation_splits, threads)
    serial = tuple(TuningConfig(replace(c.schedule, output_layout='strided'), c.backend)
                   for c in serial_configurations(target, backend, include_streaming=True))
    if threads == 1:
        return serial
    parallel = fp32_gemm_candidates(target, backend=backend, threads=threads,
        sme_tiles=((1,4),(2,2)), rhs_packings=(True,), za_packings=(True,),
        streaming_packings=(False,True), shared_packings=(True,),
        task_shapes=((64,64),), output_layout='strided', preparation_splits=preparation_splits)
    return serial + tuple(c for c in parallel if c.schedule.matrix_engine == 'sme'
        and c.schedule.threads == threads and c.schedule.task_shape == (64,64)
        and c.schedule.task_policy == 'static')


def make_problem(shape, *, layout='contiguous', fused=False, salt=0):
    if layout not in ('contiguous', 'transpose', 'reverse'):
        raise ValueError('unknown input layout')
    if type(fused) is not bool:
        raise ValueError('fused must be a boolean')
    _, values, _ = plain_problem(shape, salt)
    inputs = {}
    for key, value in values.items():
        if layout == 'transpose':
            view = np.empty(value.shape[::-1], 'f4').T
        elif layout == 'reverse':
            view = np.empty((value.shape[0], value.shape[1]*2), 'f4')[:, ::-2]
        else:
            view = np.empty_like(value)
        view[...] = value
        inputs[key] = view
    expr = input_tensor('a', inputs['a'].shape) @ input_tensor('b', inputs['b'].shape)
    reference = inputs['a'].astype('f8') @ inputs['b'].astype('f8')
    if fused:
        m, n, _ = shape
        inputs['bias'] = (((np.arange(n)+salt)%5-2)/8).astype('f4')
        inputs['row_bias'] = (((np.arange(m)+salt)%3-1)/8).astype('f4').reshape(m,1)
        expr = (expr*.5 + input_tensor('bias',(n,)) + input_tensor('row_bias',(m,1))).relu()
        reference = np.maximum(reference*.5 + inputs['bias'] + inputs['row_bias'], 0)
    return Kernel('tuned_fp32_layouts',expr), inputs, (reference,)


def output_buffer(shape):
    count = int(np.prod(shape))
    storage = np.full(2*count+32, 12345, 'f4')
    output = storage[16:16+2*count:2].reshape(shape)
    touched = np.zeros(storage.size, bool)
    touched[16:16+2*count:2] = True
    return storage, output, touched


def replay(bundle_path, spec):
    """Run a trusted exported bundle without constructing a compiler."""
    bundle = OperatorBundle(bundle_path)
    manifest = bundle.manifest
    schedule = (Schedule(**manifest['schedule']) if manifest['kind']=='parallel' else
                Schedule(**manifest['libraries'][manifest['children'][0]]['artifact']['metadata']['schedule']))
    pool_context = bundle.create_pool(placement='compact') if schedule.threads > 1 else nullcontext(None)
    with pool_context as pool:
        exe = bundle.load(pool=pool)
        _, inputs, _ = make_problem(**spec, salt=2)
        backing, output, touched = output_buffer(spec['shape'][:2])
        scratch = np.full(exe.workspace_bytes+128, 165, 'u1')
        call = exe.prepare(**inputs, outputs=(output,), workspace=scratch[64:-64])
        for salt in (2,3,4):
            _, fresh, reference = make_problem(**spec, salt=salt)
            for key in inputs:
                inputs[key][...] = fresh[key]
            scratch[64:-64].fill(0xA5)
            np.testing.assert_array_equal(call()[0], reference[0])
            np.testing.assert_array_equal(backing[~touched], 12345)
            np.testing.assert_array_equal(scratch[:64], 165)
            np.testing.assert_array_equal(scratch[-64:], 165)
    return dict(correct=True, changed_inputs=3, guards=True,
                schedule=schedule.to_dict())


def run(directory, spec, *, backend='llvm', threads=1, preparation_splits=(1,)):
    from aks.pool import NativePool
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    compiler = Compiler(cache_dir=directory/'kernels')
    original_affinity = os.sched_getaffinity(0)
    cpus = CpuTopology.host().select(threads, policy='compact')
    os.sched_setaffinity(0, cpus)
    try:
        pool_context = NativePool(threads, cpus=cpus, compiler=compiler) if threads > 1 else nullcontext(None)
        with pool_context as pool:
            target = pool.target if pool else Target.host()
            configs = configurations(target, backend, threads=threads, preparation_splits=preparation_splits)
            kernel, inputs, reference = make_problem(**spec)
            capacity = max(compiler.inspect(kernel, schedule=c.schedule, backend=c.backend,
                target=target).workspace_bytes for c in configs)
            backing, output, touched = output_buffer(spec['shape'][:2])
            scratch = np.full(capacity+128, 165, 'u1')
            options = tuning_options(compiler, target, (output,), scratch[64:-64], max_candidates=len(configs))
            options['environment'] = {'memory':'caller-NumPy-first-touch-after-pinning', 'layout':spec['layout']}
            options['pool'] = pool
            result = tune_cached(kernel, inputs, configs, database=TuningDatabase(directory/'policies.sqlite3'),
                                 reference=reference, **options)
            report_path = directory/('search-'+result.cache_key+'.json')
            if report_path.exists():
                if load_tuning_report(report_path)!=result.report:
                    raise ValueError('saved policy report differs from the restored search')
            else:
                result.save(report_path)
            np.testing.assert_array_equal(result.call()[0], reference[0])
            np.testing.assert_array_equal(backing[~touched],12345)
            np.testing.assert_array_equal(scratch[:64],165)
            np.testing.assert_array_equal(scratch[-64:],165)
            bundle = directory/('bundle-'+result.cache_key)
            if not bundle.exists():
                export_bundle(result.call.executable,bundle)
            summary = dict(spec=spec, backend=backend, threads=threads, cpus=list(cpus),
                reused=result.reused, configuration=result.configuration.to_dict(),
                candidate_count=len(configs), bundle=bundle.name)
            (directory/'selection.json').write_text(json.dumps(summary,indent=2)+'\n')
            return summary
    finally:
        os.sched_setaffinity(0, original_affinity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--shape', nargs=3, type=int, default=(193,257,129))
    parser.add_argument('--layout', choices=('contiguous','transpose','reverse'), default='reverse')
    parser.add_argument('--fused', action='store_true')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--preparation-splits', nargs='+', type=int, default=[1])
    parser.add_argument('--backend', choices=('llvm','c'), default='llvm')
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    if args.replay:
        # Deliberately make rebuilding impossible in the independent replay process.
        from unittest.mock import patch
        selected = json.loads((args.directory/'selection.json').read_text())
        with patch('aks.runtime.Compiler.__init__',side_effect=AssertionError('AOT constructed compiler')), \
             patch('subprocess.run',side_effect=AssertionError('AOT called toolchain')):
            result = replay(args.directory/selected['bundle'], selected['spec'])
        result.update(fresh_process=True, compiler_disabled=True)
        (args.directory/'aot.json').write_text(json.dumps(result,indent=2)+'\n')
    else:
        result = run(args.directory, dict(shape=tuple(args.shape),layout=args.layout,fused=args.fused),
                     backend=args.backend, threads=args.threads, preparation_splits=args.preparation_splits)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
