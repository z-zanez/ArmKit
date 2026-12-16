"""Shared preparation in candidate generation, search, restoration and export."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing

from aks import (OperatorBundle, PreflightPolicy, Schedule, TuningConfig,
                 TuningDatabase, export_bundle, fp32_gemm_candidates,
                 packed_gemm_candidates, restore_tuning, tune_cached)
from test_preparation import TARGET, matrix
from test_output_layout import destination


class SharedCandidateTests(unittest.TestCase):
    def test_explicit_choices_preserve_defaults_and_serial_direct_candidates(self):
        for generate in (fp32_gemm_candidates,
                         lambda target, **kw: packed_gemm_candidates(target, 'i8', **kw)):
            baseline = generate(TARGET, threads=2, task_axes=(1, 0))
            self.assertEqual(baseline, generate(TARGET, threads=2, task_axes=(1, 0),
                                               shared_packings=(False,)))
            both = generate(TARGET, threads=2, task_axes=(1, 0), shared_packings=(False, True))
            self.assertEqual(tuple(c for c in both if not c.schedule.shared_packing), baseline)
            shared = [c for c in both if c.schedule.shared_packing]
            self.assertEqual(len(shared), sum(c.schedule.threads > 1 for c in baseline))
            self.assertEqual({c.schedule.task_axis for c in shared}, {0, 1})
            self.assertEqual({c.schedule.task_policy for c in shared}, {'caller', 'static', 'dynamic'})
            self.assertTrue(all(c.schedule.threads == 2 for c in shared))
            self.assertEqual(generate(TARGET), generate(TARGET, shared_packings=(False, True)))
            only = generate(TARGET, threads=2, shared_packings=(True,))
            self.assertTrue(all(c.schedule.threads == 1 or c.schedule.shared_packing for c in only))

    def test_invalid_choices_rejected_even_without_parallel_hardware(self):
        for generate in (fp32_gemm_candidates,
                         lambda target, **kw: packed_gemm_candidates(target, 'i8', **kw)):
            for values in ((), (False, False), (0,), (1,), 'yes', None, (True, 'false')):
                with self.subTest(values=values), self.assertRaisesRegex(ValueError, 'shared_packings'):
                    generate(TARGET, shared_packings=values)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeSharedTuningTests(unittest.TestCase):
    artifact_prefix = 'shared'

    def mixed_configs(self, base, backend):
        return tuple(TuningConfig(replace(base, shared_packing=shared), backend)
                     for shared in (False, True))

    def search_configs(self, base, backend):
        return tuple(TuningConfig(replace(base, task_axis=axis), backend) for axis in (0, 1))

    def test_mixed_private_and_shared_candidates(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / (self.artifact_prefix + '-mixed-tuning')
            root.mkdir(parents=True)
            database = TuningDatabase(root / 'policies.sqlite')
            with NativePool(2, compiler=compiler) as pool:
                for dtype in ('f32', 'i8'):
                    graph = matrix(dtype, shape=(7, 23, 9))
                    inputs = {node.attr('name'): np.ones(node.shape, dtype=node.dtype.numpy_name)
                              for node in graph.inputs}
                    for backend in ('c', 'llvm'):
                        base = Schedule(matrix_engine='sme', tile=(16, 32, 32), threads=2,
                                        task_rows=4, task_policy='static')
                        configs = self.mixed_configs(base, backend)
                        result = tune_cached(graph, inputs, configs, compiler=compiler,
                            database=database, pool=pool, target=pool.target, reference=graph.interpret(**inputs),
                            rtol=0, atol=0, environment={'memory': 'caller-default-first-touch'},
                            objective='native', rounds=3, repetitions=2, warmups=1,
                            preflight=PreflightPolicy(max_tasks=32))
                        self.assertFalse(result.reused)
                        self.assertEqual([r['status'] for r in result.report['candidates']], ['measured'] * len(configs))
                        self.assertEqual(result.report['retained_workspace_bytes'],
                                         sum(r['workspace_bytes'] for r in result.report['candidates']))
                        result.save(root / f'{dtype}-{backend}.json')
                        with patch('subprocess.run', side_effect=AssertionError('candidate export rebuilt')):
                            for index, config in enumerate(configs):
                                executable = compiler.build(graph, schedule=config.schedule,
                                    backend=backend, target=pool.target, pool=pool)
                                export_bundle(executable, root / f'{dtype}-{backend}-candidate-{index}')

    def test_search_restore_database_and_export(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / (self.artifact_prefix + '-tuning')
            root.mkdir(parents=True)
            database = TuningDatabase(root / 'policies.sqlite')
            records = []
            with NativePool(2, compiler=compiler) as pool:
                for kind in ('f32', 'i8', 'scaled', 'f16', 'bf16'):
                    dtype = 'i8' if kind == 'scaled' else kind
                    graph = matrix(dtype, shape=(19, 35, 13),
                                   block=(8, 16, 8) if kind == 'scaled' else None)
                    rng = np.random.default_rng(615)
                    inputs = {}
                    for node in graph.inputs:
                        data = rng.integers(-2, 3, node.shape).astype(node.dtype.numpy_name)
                        if node.attr('name') in ('sa', 'sb'): data = data * .125 + .5
                        storage = np.zeros((*data.shape[:-1], data.shape[-1] * 2), dtype=data.dtype)
                        storage[..., ::2] = data
                        inputs[node.attr('name')] = storage[..., ::2]
                    for backend in ('c', 'llvm'):
                        for objective in ('checked', 'native'):
                            name = f'{kind}-{backend}-{objective}'
                            base = Schedule(matrix_engine='sme', tile=(16, 32, 32), threads=2,
                                task_rows=16, task_policy='static', shared_packing=True,
                                output_layout='strided', bf16_mode='sme-standard' if kind == 'bf16' else 'strict')
                            configs = self.search_configs(base, backend)
                            reference = graph.interpret(**inputs)[0]
                            backing, output, touched = destination(reference.shape, reference.dtype, 'padded')
                            capacity = max(compiler.inspect(graph, schedule=c.schedule,
                                backend=c.backend, target=pool.target).workspace_bytes for c in configs)
                            workspace = np.empty(capacity, 'u1')
                            options = dict(compiler=compiler, pool=pool, target=pool.target, rtol=0, atol=0,
                                environment={'memory': 'caller-default-first-touch'}, objective=objective,
                                workspace=workspace, workspace_limit=capacity)
                            search = dict(rounds=3, repetitions=2, warmups=1, max_seconds=300,
                                          preflight=PreflightPolicy(max_tasks=32))
                            with self.subTest(name=name):
                                result = tune_cached(graph, inputs, configs, database=database,
                                    outputs=(output,), reference=(reference,), **options, **search)
                                self.assertFalse(result.reused)
                                self.assertEqual([r['status'] for r in result.report['candidates']], ['measured'] * 2)
                                self.assertEqual(result.report['retained_workspace_bytes'], capacity)
                                path = root / (name + '.json')
                                result.save(path)
                                with patch('subprocess.run', side_effect=AssertionError('candidate export rebuilt')):
                                    for index, config in enumerate(configs):
                                        executable = compiler.build(graph, schedule=config.schedule,
                                            backend=backend, target=pool.target, pool=pool)
                                        export_bundle(executable, root / f'{name}-candidate-{index}')
                                # Fresh addresses and a single changed operand expose stale packed inputs.
                                fresh_inputs = {}
                                for key, value in inputs.items():
                                    new = np.empty((*value.shape[:-1], value.shape[-1] * 2), dtype=value.dtype)[..., ::2]
                                    new[...] = value
                                    fresh_inputs[key] = new
                                fresh_inputs['a'][...] = -fresh_inputs['a']
                                fresh_ref = graph.interpret(**fresh_inputs)[0]
                                fresh_backing, fresh, fresh_touched = destination(reference.shape, reference.dtype, 'padded')
                                options['workspace'] = np.empty_like(workspace)
                                with patch('subprocess.run', side_effect=AssertionError('unexpected rebuild')), \
                                     patch('aks.tuning.time.perf_counter_ns', side_effect=AssertionError('unexpected retiming')):
                                    restored = restore_tuning(path, graph, fresh_inputs, configs,
                                        outputs=(fresh,), reference=(fresh_ref,), **options)
                                    cached = tune_cached(graph, fresh_inputs, configs, database=database,
                                        outputs=(fresh,), reference=(fresh_ref,), **options, **search)
                                self.assertTrue(restored.reused and cached.reused)
                                np.testing.assert_array_equal(fresh, fresh_ref)
                                # Neither changed operands nor scale inputs may persist across invocations.
                                for key in fresh_inputs:
                                    fresh_inputs[key][...] = -fresh_inputs[key]
                                    options['workspace'].fill(0xA5)
                                    restored.call()
                                    np.testing.assert_array_equal(fresh, graph.interpret(**fresh_inputs)[0])
                                export_bundle(result.call.executable, root / (name + '-aot'))
                                with patch('subprocess.run', side_effect=AssertionError('AOT compiled')):
                                    loaded = OperatorBundle(root / (name + '-aot')).load(pool=pool)
                                    loaded.prepare(**fresh_inputs, outputs=(fresh,))()
                                np.testing.assert_array_equal(fresh, graph.interpret(**fresh_inputs)[0])
                                np.testing.assert_array_equal(backing[~touched], 93)
                                np.testing.assert_array_equal(fresh_backing[~fresh_touched], 93)
                                with self.assertRaisesRegex(ValueError, 'caller-approved'):
                                    restore_tuning(path, graph, fresh_inputs,
                                        (TuningConfig(replace(base, shared_packing=False), backend),),
                                        outputs=(fresh,), reference=(graph.interpret(**fresh_inputs)[0],), **options)
                                records.append(dict(name=name, workspace_bytes=capacity,
                                    restored=True, database_hit=True, mutation_replays=len(fresh_inputs),
                                    workspace_poisoned=True, output_guards=True, private_restore_rejected=True,
                                    bundle=name + '-aot'))
            (root / 'cases.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    unittest.main()
