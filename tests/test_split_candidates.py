"""Shared FP32 producer choices through planning, tuning and deployment."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import (Kernel, Schedule, Target, TuningDatabase, export_bundle,
                 fp32_gemm_candidates, input_tensor, plan_schedules, tune_auto,
                 tune_cached)
from aks.runtime import Compiler
from examples.tuned_fp32_layouts import configurations, make_problem, output_buffer
from test_auto_schedule import TARGET, offline_compiler


class SplitCandidateTests(unittest.TestCase):
    def test_expansion_preserves_original_order_and_nonshared_paths(self):
        for target in (TARGET, Target('other'), Target('aarch64-linux-gnu', features=('sve',), sve_bits=256)):
            for backend in ('llvm', 'c'):
                options = dict(backend=backend, threads=4, task_axes=(1, 0),
                    shared_packings=(False, True), task_shapes=((32, 64),))
                original = fp32_gemm_candidates(target, **options)
                self.assertEqual(original, fp32_gemm_candidates(target, preparation_splits=[1], **options))
                expanded = fp32_gemm_candidates(target, preparation_splits=(1, 2, 4), **options)
                self.assertEqual(original, tuple(c for c in expanded if c.schedule.preparation_splits == 1))
                self.assertEqual(len(expanded), len(set(expanded)))
                split = [c for c in expanded if c.schedule.preparation_splits > 1]
                self.assertTrue(all(c.schedule.shared_packing and c.schedule.matrix_engine == 'sme'
                                    and c.schedule.threads == 4 for c in split))
                if 'sme' not in target.features:
                    self.assertEqual(original, expanded)
                else:
                    self.assertEqual({c.schedule.preparation_splits for c in split}, {2, 4})

    def test_explicit_order_and_exclusion(self):
        for choices in ((4, 2, 1), (2,)):
            configs = fp32_gemm_candidates(TARGET, threads=4, sme_tiles=((2, 2),),
                shared_packings=(True,), preparation_splits=choices)
            shared = [c.schedule for c in configs if c.schedule.shared_packing
                      and c.schedule.matrix_engine == 'sme']
            self.assertEqual([s.preparation_splits for s in shared], [v for v in choices for _ in range(3)])
            for config in configs:
                self.assertEqual(Schedule(**config.schedule.to_dict()), config.schedule)

    def test_invalid_choices_and_missing_shared_contract(self):
        for choices in (None, (), True, 2, (True,), (0,), (-1,), (5,), (2, 2), ('2',), {1, 2}):
            for target in (TARGET, Target('other')):
                with self.subTest(choices=choices), self.assertRaisesRegex(ValueError, 'preparation_splits'):
                    fp32_gemm_candidates(target, threads=4, shared_packings=(True,), preparation_splits=choices)
        with self.assertRaisesRegex(ValueError, 'shared_packings'):
            fp32_gemm_candidates(TARGET, threads=4, preparation_splits=(1, 2))
        with self.assertRaisesRegex(ValueError, 'preparation_splits'):
            configurations(TARGET, preparation_splits=(2,))

    def test_discovery_defaults_and_actual_lowering(self):
        compiler = offline_compiler()
        for backend in ('llvm', 'c'):
            for shape in ((19, 37, 23), (1536, 1536, 512)):
                kernel, _, _ = make_problem(shape)
                for space in ('basic', 'resource-aware'):
                    opts = dict(compiler=compiler, target=TARGET, backend=backend, threads=4,
                                task_waves=(1,), search_space=space)
                    original = plan_schedules(kernel, **opts)
                    self.assertEqual(original.report, plan_schedules(kernel, preparation_splits=[1], **opts).report)
                    expanded = plan_schedules(kernel, preparation_splits=(1, 2), **opts)
                    baseline_rows = [r for r in expanded.report['candidates']
                                     if r['configuration']['schedule'].get('preparation_splits', 1) == 1]
                    self.assertEqual(original.report['candidates'], baseline_rows)
                    split = [c for c in expanded.configurations if c.schedule.preparation_splits == 2]
                    self.assertTrue(split)
                    self.assertEqual(expanded.report['preparation_splits'], [1, 2])
                    self.assertEqual(len(expanded.configurations), len(set(expanded.configurations)))
                    for config in split:
                        base = replace(config.schedule, preparation_splits=1)
                        before = compiler.inspect(kernel, backend=backend, schedule=base, target=TARGET)
                        after = compiler.inspect(kernel, backend=backend, schedule=config.schedule, target=TARGET)
                        self.assertEqual(before.workspace_bytes, after.workspace_bytes)
        limited = plan_schedules(kernel, **opts, preparation_splits=(1, 2), workspace_limit=0)
        self.assertTrue(any(r['status'] == 'workspace-skipped' and
                            r['configuration']['schedule'].get('preparation_splits') == 2
                            for r in limited.report['candidates']))

    def test_discovery_rejects_inapplicable_explicit_splits(self):
        values = [input_tensor('x', (17,)).tanh()]
        for dtype in ('i8', 'f16', 'bf16'):
            values.append(input_tensor('a', (3, 5), dtype) @ input_tensor('b', (5, 7), dtype))
        for expr in values:
            with self.assertRaisesRegex(ValueError, 'one FP32'):
                plan_schedules(Kernel('other', expr), compiler=offline_compiler(), target=TARGET,
                    threads=4, task_waves=(1,), preparation_splits=(1, 2))
        graph, _, _ = make_problem((19, 37, 23))
        with self.assertRaisesRegex(ValueError, 'task_waves'):
            plan_schedules(graph, compiler=offline_compiler(), target=TARGET,
                           threads=4, preparation_splits=(1, 2))

    def test_auto_wrapper_binds_and_records_choices(self):
        graph = Kernel('symbolic', input_tensor('a', ('M', 'K')) @ input_tensor('b', ('K', 'N')))
        inputs = dict(a=np.ones((33, 17), 'f4'), b=np.ones((17, 65), 'f4'))
        with patch('aks.auto_schedule.tune', return_value='selected') as tuner:
            result = tune_auto(graph, inputs, compiler=offline_compiler(), target=TARGET,
                pool=SimpleNamespace(cpus=(0, 1, 2, 3)), search_space='resource-aware',
                preparation_splits=(1, 2), reference=(), rtol=0, atol=0, environment={'memory': 'test'})
        self.assertEqual(result, 'selected')
        args, options = tuner.call_args
        self.assertTrue(args[0].is_concrete)
        self.assertNotIn('preparation_splits', options)
        self.assertEqual(options['environment']['aks_schedule_discovery']['preparation_splits'], [1, 2])
        self.assertTrue(any(c.schedule.preparation_splits == 2 for c in args[2]))

    def test_example_retains_serial_and_default_space(self):
        for backend in ('llvm', 'c'):
            original = configurations(TARGET, backend, threads=4)
            expanded = configurations(TARGET, backend, threads=4, preparation_splits=(1, 2))
            self.assertEqual(len(original), 18)
            self.assertEqual(len(expanded), 22)
            self.assertEqual(original, tuple(c for c in expanded if c.schedule.preparation_splits == 1))
            self.assertEqual(configurations(TARGET, backend), expanded[:14])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeSplitCandidateTests(unittest.TestCase):
    def test_search_cache_and_both_split_bundles(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'split-candidates'
            root.mkdir(parents=True)
            compiler = Compiler(cache_dir=root / 'kernels')
            database = TuningDatabase(root / 'policies.sqlite3')
            cpus = CpuTopology.host().select(4, policy='single-numa')
            records = []
            with NativePool(4, cpus=cpus, compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    spec = dict(shape=(65, 97, 31), layout='reverse', fused=True)
                    kernel, inputs, reference = make_problem(**spec)
                    configs = tuple(c for c in fp32_gemm_candidates(pool.target, backend=backend,
                        threads=4, sme_tiles=((2, 2),), rhs_packings=(True,), za_packings=(True,),
                        streaming_packings=(True,), task_shapes=((32, 32),), shared_packings=(True,),
                        preparation_splits=(1, 2), output_layout='strided')
                        if c.schedule.task_shape == (32, 32) and c.schedule.task_policy == 'static'
                        and c.schedule.matrix_engine == 'sme')
                    self.assertEqual([c.schedule.preparation_splits for c in configs], [1, 2])
                    capacity = max(compiler.inspect(kernel, schedule=c.schedule, backend=backend,
                                   target=pool.target).workspace_bytes for c in configs)
                    backing, output, touched = output_buffer(spec['shape'][:2])
                    scratch = np.full(capacity + 128, 165, 'u1')
                    opts = dict(compiler=compiler, database=database, pool=pool, target=pool.target,
                        outputs=(output,), workspace=scratch[64:-64], workspace_limit=capacity,
                        reference=reference, rtol=0, atol=0, environment={'memory': 'caller-default'},
                        objective='native', rounds=6, repetitions=2, warmups=1, max_candidates=2, max_seconds=300)
                    selected = tune_cached(kernel, inputs, configs, **opts)
                    self.assertFalse(selected.reused)
                    self.assertEqual([r['status'] for r in selected.report['candidates']], ['measured', 'measured'])
                    selected.save(root / (backend + '-search.json'))
                    _, fresh, fresh_reference = make_problem(**spec, salt=1)
                    self.assertTrue(all(fresh[k].ctypes.data != inputs[k].ctypes.data for k in inputs))
                    with patch('aks.tuning_database.tune', side_effect=AssertionError('cache repeated search')), \
                         patch('subprocess.run', side_effect=AssertionError('cache rebuilt kernel')):
                        restored = tune_cached(kernel, fresh, configs, **{**opts, 'reference': fresh_reference})
                        self.assertTrue(restored.reused)
                        self.assertEqual(restored.cache_key, selected.cache_key)
                        np.testing.assert_array_equal(restored.call()[0], fresh_reference[0])
                        for config in configs:
                            directory = root / (backend + '-split-' + str(config.schedule.preparation_splits))
                            directory.mkdir()
                            executable = compiler.build(kernel, backend=backend, schedule=config.schedule,
                                                        pool=pool, target=pool.target)
                            export_bundle(executable, directory / 'bundle')
                            (directory / 'selection.json').write_text(json.dumps(dict(bundle='bundle', spec=spec)))
                    np.testing.assert_array_equal(backing[~touched], 12345)
                    np.testing.assert_array_equal(scratch[:64], 165)
                    np.testing.assert_array_equal(scratch[-64:], 165)
                    for config in configs:
                        directory = root / (backend + '-split-' + str(config.schedule.preparation_splits))
                        subprocess.run([sys.executable, '-m', 'examples.tuned_fp32_layouts', '--replay',
                                        '--directory', str(directory)], check=True)
                        replay = json.loads((directory / 'aot.json').read_text())
                        self.assertTrue(replay['fresh_process'] and replay['compiler_disabled'] and replay['correct'])
                        self.assertEqual(replay['schedule'], config.schedule.to_dict())
                    records.append(dict(backend=backend, cache_hit=restored.reused,
                        cache_key=selected.cache_key, selected=selected.configuration.to_dict(),
                        candidates=[c.to_dict() for c in configs], fresh_process_replays=2))
            (root / 'results.json').write_text(json.dumps(records, indent=2))
            print('SPLIT_CANDIDATES_NATIVE_PASS searches=2 cache_hits=2 aot_replays=4', flush=True)


if __name__ == '__main__':
    unittest.main()
