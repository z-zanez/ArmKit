"""Batched products retain matrix choices across a vector-stage boundary."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, TuningConfig, input_tensor, jit
from aks.auto_schedule import SchedulePlan, _source_partition_resources
from aks.tuning import _composition_plan
from test_auto_schedule import TARGET, offline_compiler


def batch_transform(a, b):
    return ((a @ b).cast('f32') * .015625).exp()


def graph(dtype):
    product = input_tensor('a', (2, 1, 5, 7), dtype) @ input_tensor('b', (1, 3, 7, 9), dtype)
    return Kernel('batch_boundary', (product.cast('f32') * .015625).exp())


def seed_plan(backend, dtype, *, limit=1 << 20, direct=False):
    vector = TuningConfig(Schedule(matrix_engine='sve', tile=(1, 32, 1)), backend)
    matrix = TuningConfig(Schedule(matrix_engine='sme', streaming_packing=dtype == 'f32',
                                  za_pack=dtype == 'f32', za_export_rows=1 if dtype == 'f32' else 2), backend)
    return SchedulePlan(dict(backend=backend, output_layout='contiguous', workspace_limit=limit,
        automatic_portfolio={}, candidates=[dict(configuration=vector.to_dict(), status='eligible'),
            dict(configuration=matrix.to_dict(), status='eligible' if direct else 'unsupported')]))


class BatchedSourceResourceTests(unittest.TestCase):
    def test_boundary_retains_reference_and_generates_real_two_stage_lowering(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        for backend in ('c', 'llvm'):
            for dtype in ('f32', 'f16', 'i8'):
                kernel, seed = graph(dtype), seed_plan(backend, dtype)
                with patch('subprocess.run', side_effect=AssertionError('discovery executed code')):
                    result = _source_partition_resources(seed, kernel, compiler, TARGET, pool)
                self.assertEqual(result.configurations[0], seed.configurations[0])
                self.assertEqual(result.report['candidates'][0], seed.report['candidates'][0])
                self.assertEqual(result.report['candidates'][-1], seed.report['candidates'][-1])
                additions = [c for c in result.configurations if c.partition is not None]
                self.assertEqual(len(additions), 1)
                plan = _composition_plan(additions[0], compiler, kernel, TARGET, pool)
                self.assertEqual(len(plan.stages), 2)
                self.assertEqual([s.schedule.matrix_engine for s in plan.stages], ['sme', 'sve'])
                row = next(r for r in result.report['candidates'] if 'partition' in r['configuration'])
                self.assertEqual(row['estimate'], plan.compilation_estimate.to_dict())
                self.assertEqual(_source_partition_resources(result, kernel, compiler, TARGET, pool).report,
                                 result.report)

    def test_complete_workspace_budget_and_existing_direct_choices(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        for dtype in ('f32', 'i8'):
            kernel = graph(dtype)
            seed = seed_plan('llvm', dtype, limit=0)
            result = _source_partition_resources(seed, kernel, compiler, TARGET, pool)
            row = next(r for r in result.report['candidates'] if 'partition' in r['configuration'])
            self.assertEqual(row['status'], 'workspace-skipped')
            self.assertGreater(row['estimate']['workspace_bytes'], 0)
            self.assertFalse(any(c.partition is not None for c in result.configurations))
            direct = seed_plan('llvm', dtype, direct=True)
            self.assertEqual(_source_partition_resources(direct, kernel, compiler, TARGET, pool).report,
                             direct.report)
            self.assertEqual(_source_partition_resources(seed, kernel, compiler, TARGET, None).report, seed.report)
        first = graph('f32').outputs[0]
        kernel = Kernel('two_products', first @ input_tensor('c', (9, 3)))
        seed = seed_plan('llvm', 'f32')
        self.assertEqual(_source_partition_resources(seed, kernel, compiler, TARGET, pool).report, seed.report)

    def test_ordinary_source_tuner_receives_batched_resource_candidates(self):
        class ReachedTuner(Exception):
            pass
        for dtype in ('f32', 'i8'):
            arrays = (np.ones((2, 1, 5, 7), 'f4' if dtype == 'f32' else 'i1'),
                      np.ones((1, 3, 7, 9), 'f4' if dtype == 'f32' else 'i1'))
            with jit(batch_transform, compiler=offline_compiler(), target=TARGET,
                     pool=SimpleNamespace(cpus=(0,), target=TARGET)) as function:
                with patch('aks.source_tuning.tune', side_effect=ReachedTuner) as tuner:
                    with self.assertRaises(ReachedTuner):
                        function.tune(*arrays, reference=np.exp(np.full((2, 3, 5, 9), 7 / 64)),
                                      rtol=3e-6, atol=3e-6, environment={'validation': 'batch-source'})
                configs = tuner.call_args.args[2]
                self.assertTrue(any(c.partition is not None and
                    (c.schedule.streaming_packing if dtype == 'f32' else c.schedule.za_export_rows > 1)
                    for c in configs[:8]))
                self.assertTrue(all(c.schedule.bf16_mode == 'strict' for c in configs))
                self.assertFalse(function._compiled)

    def test_whole_grid_discovery_preserves_per_program_resources(self):
        from aks.grid_tuning import discover_configurations
        compiler, kernel = offline_compiler(), graph('i8')
        function = SimpleNamespace(schedule=None, backend='llvm')
        configs = discover_configurations(function, kernel, compiler, TARGET,
                                          {'workspace_limit': 1 << 20}, (2,))
        composed = [c for c in configs if c.partition is not None and c.schedule.za_export_rows > 1]
        self.assertTrue(composed)
        for config in composed:
            self.assertEqual(config.schedule.threads, 1)
            plan = _composition_plan(config, compiler, kernel, TARGET, SimpleNamespace(cpus=(0,)))
            self.assertLessEqual(2 * plan.compilation_estimate.workspace_bytes, 1 << 20)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled Arm execution')
class NativeBatchedSourceResourceTests(unittest.TestCase):
    def test_admitted_partition_export_without_timing(self):
        from aks import load_function
        from aks.jit import CompiledFunction
        from aks.pool import NativePool
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'batch-source-deployment'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'kernels')
        rng = np.random.default_rng(971)
        with NativePool(1, compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                for dtype in ('f32', 'i8'):
                    name = backend + '-' + dtype
                    a, b = [rng.integers(-3, 4, shape).astype('f4' if dtype == 'f32' else 'i1')
                            for shape in ((2, 1, 5, 7), (1, 3, 7, 9))]
                    a, b = a[..., ::-1], np.asfortranarray(b)
                    reference = lambda: np.exp((a.astype('f8') @ b.astype('f8')) / 64)
                    with jit(batch_transform, compiler=compiler, backend=backend, pool=pool) as function:
                        bound, _, schema = function._bind((a, b), {})
                        kernel, structure = function._trace_bound(bound)
                        candidates = _source_partition_resources(seed_plan(backend, dtype), kernel,
                                                                  compiler, pool.target, pool)
                        config = next(c for c in candidates.configurations if c.partition is not None)
                        plan = _composition_plan(config, compiler, kernel, pool.target, pool)
                        executable = plan.build(compiler, pool=pool)
                        compiled = CompiledFunction(function, executable, schema, structure, None, backend)
                        with compiled.prepare(a, b) as call:
                            np.testing.assert_allclose(call(), reference(), rtol=3e-6, atol=3e-6)
                            path = call.export(root / (name + '-bundle'))
                        a[...] = 1
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('compiled on reload')):
                            with load_function(path) as loaded:
                                np.testing.assert_allclose(loaded(a, b), reference(), rtol=3e-6, atol=3e-6)
                        print('BATCH_SOURCE_DEPLOYMENT_PASS', name, flush=True)

    def test_ordinary_selection_cache_and_compiler_free_replay(self):
        from aks import TuningDatabase, load_function
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'batch-source-resources'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'kernels')
        rng = np.random.default_rng(71031)
        for backend in ('c', 'llvm'):
            for dtype in ('f32', 'i8'):
                name = backend + '-' + dtype
                a, b = [rng.integers(-3, 4, shape).astype('f4' if dtype == 'f32' else 'i1')
                        for shape in ((2, 1, 5, 7), (1, 3, 7, 9))]
                a, b = a[..., ::-1], np.asfortranarray(b)
                reference = lambda: np.exp((a.astype('f8') @ b.astype('f8')) / 64)
                with jit(batch_transform, compiler=compiler, backend=backend) as function:
                    options = dict(reference=reference(), rtol=3e-6, atol=3e-6,
                        environment={'case': name, 'memory': 'caller-default'},
                        database=TuningDatabase(root / (name + '.sqlite')),
                        tuning=dict(objective='native', rounds=3, repetitions=2, warmups=1,
                                    max_candidates=8, max_seconds=300))
                    result = function.tune(a, b, **options)
                    result.save(root / (name + '.json'))
                    measured = [r['configuration'] for r in result.report['candidates'] if r['status'] == 'measured']
                    self.assertTrue(any('partition' in c and
                        (c['schedule'].get('streaming_packing') if dtype == 'f32' else c['schedule'].get('za_export_rows', 1) > 1)
                        for c in measured))
                    with patch('aks.native_timing.NativeTimer.measure', side_effect=AssertionError('retimed cache hit')):
                        cached = function.tune(a, b, **options)
                    self.assertTrue(cached.reused)
                    a[...] = 1
                    np.testing.assert_allclose(cached.call(), reference(), rtol=3e-6, atol=3e-6)
                    path = cached.call.export(root / (name + '-bundle'))
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('compiled during reload')):
                        with load_function(path) as loaded:
                            np.testing.assert_allclose(loaded(a, b), reference(), rtol=3e-6, atol=3e-6)
                    print('BATCH_SOURCE_RESOURCE_PASS', name, len(measured), flush=True)


if __name__ == '__main__':
    unittest.main()
