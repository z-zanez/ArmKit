"""C-only shared DAG replay, without compiler/Python in the consumer process."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from aks import (CpuTopology, Kernel, ProgramBundle, Schedule, block_scaled_matmul,
                 export_native_program, export_program, input_tensor)
from aks.pool import NativePool
from aks.runtime import Compiler, file_hash


def prepared_graph(compiler, pool, backend, dtype):
    m, k, n = 17, 19, 33
    storage = 'i8' if dtype == 'block' else dtype
    a, b = input_tensor('a', (m, k), storage), input_tensor('b', (k, n), storage)
    if dtype == 'block':
        sa, sb = input_tensor('sa', ((m+3)//4, (k+7)//8)), input_tensor('sb', ((k+7)//8, (n+7)//8))
        product = block_scaled_matmul(a, b, sa, sb, block=(4, 8, 8))
    else:
        product = a @ b
    if storage == 'i8' and dtype != 'block':
        product = product.cast('f32')
    kernel = Kernel('deployment_product', product)
    executable = compiler.build(kernel, backend=backend, target=pool.target,
        schedule=Schedule(matrix_engine='sme', output_layout='strided',
                          bf16_mode='sme-standard' if storage == 'bf16' else 'strict'))
    rhs = np.ones(b.shape, b.dtype.numpy_name)[:, ::-1]
    calls, bindings = [], {}
    for prefix in ('left', 'right'):
        values = dict(a=np.ones(a.shape, a.dtype.numpy_name)[:, ::-1], b=rhs)
        if dtype == 'block':
            values.update(sa=np.full(sa.shape, .5, 'f4'), sb=np.full(sb.shape, .5, 'f4'))
        calls.append(executable.prepare(**values))
        bindings.update((prefix+'_'+name, value) for name, value in values.items())
    join = compiler.build(Kernel('deployment_sum', input_tensor('left', (m, n))+input_tensor('right', (m, n))),
        backend=backend, target=pool.target,
        schedule=Schedule(matrix_engine='sve', tile=(1, pool.target.sve_bits//16, 1), output_layout='strided'))
    calls.append(join.prepare(left=calls[0].outputs[0], right=calls[1].outputs[0]))
    bindings['result'] = calls[-1].outputs[0]
    original = pool.prepare_graph(calls, policy='ready')
    plan = original.inspect_preparations()
    if not plan.saved_preparation_executions:
        raise AssertionError('fixture did not share packing')
    return plan.prepare(), bindings


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeProgramPreparationCTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AKS_PRIOR_PREPARATION_ARTIFACTS'), 'requires prior native artifacts')
    def test_prior_bundles_prune_unused_calls_without_numerical_rebuild(self):
        from aks.native_program import program_spec
        prior = Path(os.environ['AKS_PRIOR_PREPARATION_ARTIFACTS'])/'program-preparation-c'
        proof = json.loads((prior/'results.json').read_text())
        consumer = prior/'consumer'
        self.assertEqual(file_hash(consumer), proof['consumer_sha256'])
        compiler, rows = Compiler(), []
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'program-pruned-c'
        root.mkdir(parents=True, exist_ok=False)
        environment = dict(os.environ, PATH='/aks-no-python-or-compiler', PYTHONPATH='', PYTHONHOME='')
        for case in proof['cases']:
            name = case['backend']+'-'+case['dtype']
            bundle = ProgramBundle(prior/(name+'-bundle'))
            before = json.loads((prior/(name+'-moved')/'runtime/program_plan.json').read_text())
            after = program_spec(bundle)
            self.assertLess(len(after['calls']), len(before['calls']))
            self.assertLess(len(after['operators']), len(before['operators']))
            self.assertLess(after['private_bytes'], before['private_bytes'])
            self.assertEqual(after['aggregate'], before['aggregate'])
            for old, new in zip(before['bindings'], after['bindings']):
                self.assertEqual(old['name'], new['name'])
                old_view, new_view = before['views'][old['view']], after['views'][new['view']]
                self.assertEqual({k: v for k, v in old_view.items() if k != 'storage'},
                                 {k: v for k, v in new_view.items() if k != 'storage'})
                self.assertEqual(before['storages'][old_view['storage']], after['storages'][new_view['storage']])
            with patch.object(Compiler, 'build', side_effect=AssertionError('numerical rebuild')), \
                    patch.object(Compiler, '_build_artifact', side_effect=AssertionError('numerical rebuild')):
                exported = export_native_program(bundle, root/name, compiler=compiler)
            arguments = [str(consumer), str(exported/'runtime/program.so'), str(exported), 'matrix']
            result = subprocess.run(arguments, capture_output=True, text=True, env=environment, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertIn('NATIVE_PROGRAM_C_PASS', result.stdout)
            omitted = set(before['operator_paths'])-set(after['operator_paths'])
            protected = next(path for path in bundle.manifest['files'] if path.endswith('.so')
                             and any(path.startswith(prefix+'/') for prefix in omitted))
            path = exported/protected
            saved = path.read_bytes()
            path.write_bytes(saved+b'changed')
            try:
                rejected = subprocess.run([*arguments[:-1], 'reject'], capture_output=True,
                    text=True, env=environment, timeout=45)
                self.assertEqual(rejected.returncode, 0, rejected.stdout+rejected.stderr)
                self.assertIn('NATIVE_PROGRAM_REJECT_PASS', rejected.stdout)
            finally:
                path.write_bytes(saved)
            rows.append(dict(backend=case['backend'], dtype=case['dtype'], replays=3,
                calls_before=len(before['calls']), calls_after=len(after['calls']),
                operators_before=len(before['operators']), operators_after=len(after['operators']),
                private_bytes=after['private_bytes'], previous_private_bytes=before['private_bytes'],
                views_before=len(before['views']), views_after=len(after['views']),
                storages_before=len(before['storages']), storages_after=len(after['storages']),
                omitted_file_still_verified=True,
                source_manifest_sha256=file_hash(bundle.directory/'program.json'),
                adapter_sha256=file_hash(exported/'runtime/program.so')))
            print('PROGRAM_PRUNED_C_PASS', name, flush=True)
        (root/'results.json').write_text(json.dumps(dict(status='passed', cases=rows,
            reused_native_artifacts_from_job=1801841, consumer_sha256=file_hash(consumer),
            numerical_rebuild=False, timing=False), indent=2)+'\n', encoding='utf-8')

    def test_c_only_all_types_and_backends(self):
        compiler, cases = Compiler(), []
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'program-preparation-c'
        root.mkdir(parents=True, exist_ok=False)
        native = Path(__import__('aks').__file__).parent/'native'
        headers = root/'headers/aks'
        headers.mkdir(parents=True)
        for name in ('program.h', 'deployment.h', 'pool.h'):
            shutil.copyfile(native/name, headers/name)
        consumer = root/'consumer'
        command = [compiler.identity['compiler'], *compiler.toolchain.flags, '-std=c11', '-O2', '-pthread',
            '-I'+str(headers.parent), str(Path(__file__).with_name('native_program_probe.c')),
            '-ldl', '-o', str(consumer)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        environment = dict(os.environ, PATH='/aks-no-python-or-compiler', PYTHONPATH='', PYTHONHOME='')
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                for dtype in ('f32', 'f16', 'bf16', 'i8', 'block'):
                    name = backend+'-'+dtype
                    graph, bindings = prepared_graph(compiler, pool, backend, dtype)
                    export_program(graph, root/(name+'-bundle'), bindings=bindings)
                    bundle = ProgramBundle(root/(name+'-bundle'))
                    from aks.native_program import program_spec
                    budget = program_spec(bundle)['private_bytes']
                    # Compare static C storage on both sides; Python bindings
                    # may have omitted buffers using their bound stride guards.
                    original_path = root/(name+'-original-bundle')
                    export_program(graph._original_preparation_graph, original_path, bindings=bindings)
                    previous = (program_spec(ProgramBundle(original_path))['private_bytes']
                                + bundle._preparation_layout.workspace_bytes)
                    self.assertLess(budget, previous)
                    with patch.object(Compiler, 'build', side_effect=AssertionError('numerical rebuild')), \
                            patch.object(Compiler, '_build_artifact', side_effect=AssertionError('numerical rebuild')):
                        exported = export_native_program(bundle, root/(name+'-export'), compiler=compiler)
                    moved = exported.rename(root/(name+'-moved'))
                    arguments = [str(consumer), str(moved/'runtime/program.so'), str(moved), 'matrix']
                    result = subprocess.run(arguments, capture_output=True, text=True, env=environment, timeout=90)
                    self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                    self.assertIn('NATIVE_PROGRAM_C_PASS', result.stdout)
                    stage = bundle.manifest['shared_preparation']['stages'][0]
                    path = moved/stage['library']
                    saved = path.read_bytes()
                    self.assertEqual(file_hash(path), stage['artifact']['library_sha256'])
                    path.write_bytes(saved+b'changed')
                    try:
                        rejected = subprocess.run([*arguments[:-1], 'reject'], capture_output=True,
                            text=True, env=environment, timeout=45)
                        self.assertEqual(rejected.returncode, 0, rejected.stdout+rejected.stderr)
                        self.assertIn('NATIVE_PROGRAM_REJECT_PASS', rejected.stdout)
                    finally:
                        path.write_bytes(saved)
                    cases.append(dict(backend=backend, dtype=dtype, c_only=True, replays=3,
                        private_bytes=budget, previous_private_bytes=previous,
                        corrupt_stage_rejected=True, stdout=result.stdout,
                        manifest_sha256=file_hash(moved/'program.json'),
                        adapter_sha256=file_hash(moved/'runtime/program.so')))
                    print('PROGRAM_PREPARATION_C_PASS', backend, dtype, flush=True)
        (root/'results.json').write_text(json.dumps(dict(status='passed', cases=cases,
            consumer_sha256=file_hash(consumer), numerical_rebuild_at_export=False,
            timing=False), indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    unittest.main()
