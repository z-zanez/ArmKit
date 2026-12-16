"""Candidate-local reuse preserves source identity, boundaries and diagnostics."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.compilation_reuse import _ACTIVE, compilation_scope
from aks.runtime import Compiler
from aks.shared_launch import lower_shared, shared_source_records
from test_auto_schedule import TARGET, offline_compiler
from test_source_maps import source_mapped_matmul
from test_stage_source_reuse import fixture


class CompilationReuseTests(unittest.TestCase):
    def setUp(self):
        self.compiler = offline_compiler()
        self.kernel = Kernel('candidate_source', input_tensor('x', (9, 19)) + 1)
        self.schedule = Schedule()

    def source(self, compiler=None, kernel=None, backend='llvm', schedule=None, target=TARGET):
        return (compiler or self.compiler)._source(kernel or self.kernel, backend,
                                                   schedule or self.schedule, target)

    def test_column_export_policy_is_part_of_cached_emission_identity(self):
        from aks.compilation_reuse import reuse_emission
        calls = []
        @reuse_emission('column-policy-test')
        def emit(compiler, kernel, backend, schedule, target):
            calls.append(schedule._column_exports)
            return schedule._column_exports
        with compilation_scope(self.compiler):
            for enabled in (False, True, False, True):
                schedule = Schedule(matrix_engine='sme', _column_exports=enabled)
                self.assertEqual(emit(self.compiler, self.kernel, 'llvm', schedule, TARGET), enabled)
        self.assertEqual(calls, [False, True])

    def test_inspect_then_build_emits_once_and_preserves_artifact(self):
        import aks.runtime as runtime
        for backend in ('llvm', 'c'):
            expected = self.source(backend=backend)
            built = []
            def artifact(source, actual_backend, metadata):
                built.append((source, metadata['flags'], metadata))
                self.assertEqual(actual_backend, backend)
                return 'not-loaded.so', {'metadata': metadata}
            with patch.object(runtime, 'lower', wraps=runtime.lower) as lower, \
                 patch.object(runtime.platform, 'system', return_value='Linux'), \
                 patch.object(self.compiler, '_build_artifact', side_effect=artifact), \
                 patch.object(runtime, 'Executable') as executable:
                with compilation_scope(self.compiler):
                    estimate = self.compiler.inspect(self.kernel, backend=backend, schedule=self.schedule, target=TARGET)
                    self.compiler.build(self.kernel, backend=backend, schedule=self.schedule, target=TARGET)
                self.assertEqual(lower.call_count, 1)
                self.assertEqual(executable.call_count, 1)
            self.assertEqual(built, [expected])
            self.assertEqual(estimate.workspace_bytes, expected[2]['workspace_bytes'])

    def test_mutated_metadata_cannot_poison_reuse(self):
        expected = self.source()
        with compilation_scope(self.compiler):
            first = self.source()
            first[1].append('-changed')
            first[2]['kernel'].clear()
            second = self.source()
            self.assertEqual(second, expected)
            second[2]['toolchain'].clear()
            self.assertEqual(self.source(), expected)
        self.assertEqual(self.source(), expected)

    def test_full_source_locations_and_key_components_remain_distinct(self):
        import aks.runtime as runtime
        graph = source_mapped_matmul.trace(input_tensor('x', (32, 19)), input_tensor('rhs', (19, 33)))
        data = graph.to_dict()
        data['source_map']['locations'][0]['line'] += 1
        other = Kernel.from_json(json.dumps(data))
        self.assertEqual(graph.digest, other.digest)
        with compilation_scope(self.compiler), patch.object(runtime, 'lower', wraps=runtime.lower) as lower:
            self.source(kernel=graph)
            self.source(kernel=other)
            self.assertEqual(lower.call_count, 2)
            self.source(kernel=other, backend='c')
            self.source(kernel=other, schedule=Schedule(workspace_reuse=True))
            self.source(kernel=other, target=replace(TARGET, sve_bits=128, sme_bits=128))
            self.compiler.identity['version'] += ' changed'
            self.source(kernel=other)
            self.assertEqual(lower.call_count, 6)

    def test_shared_ir_sources_and_metadata_are_independent(self):
        kernel, schedule, _ = fixture(split=2)
        for backend in ('llvm', 'c'):
            expected = shared_source_records(self.compiler, kernel, backend, schedule, TARGET)
            with patch('aks.shared_launch.lower_shared', wraps=lower_shared) as lower:
                with compilation_scope(self.compiler):
                    self.compiler.inspect(kernel, backend=backend, schedule=schedule, target=TARGET)
                    stages, records = shared_source_records(self.compiler, kernel, backend, schedule, TARGET)
                    self.assertEqual(lower.call_count, 1)
                    self.assertEqual(stages.plan.to_dict(), expected[0].plan.to_dict())
                    self.assertEqual(records, expected[1])
                    stages.producers[0].program.body.clear()
                    records[0][2]['kernel'].clear()
                    fresh, fresh_records = shared_source_records(self.compiler, kernel, backend, schedule, TARGET)
                    self.assertEqual(fresh_records, expected[1])
                    self.assertTrue(fresh.producers[0].program.body)
                shared_source_records(self.compiler, kernel, backend, schedule, TARGET)
                self.assertEqual(lower.call_count, 2)

    def test_unscoped_shared_build_remains_streamed(self):
        import aks.shared_launch as shared
        kernel, schedule, _ = fixture()
        events = []
        original = shared.stage_sources
        def records(*args):
            for record in original(*args):
                events.append('emit')
                yield record
        def artifact(source, backend, metadata):
            events.append('build')
            return 'not-loaded.so', {'metadata': metadata}
        with patch.object(shared, 'stage_sources', side_effect=records), \
             patch.object(shared, '_StageBinary'), patch('aks.parallel.ParallelExecutable'), \
             patch.object(self.compiler, '_build_artifact', side_effect=artifact):
            shared.build_shared(self.compiler, kernel, 'llvm', schedule, TARGET, SimpleNamespace(target=TARGET))
        self.assertGreater(len(events), 2)
        self.assertEqual(events, ['emit', 'build'] * (len(events) // 2))

    def test_nested_exception_thread_and_closed_context_boundaries(self):
        import aks.runtime as runtime
        with patch.object(runtime, 'lower', wraps=runtime.lower) as lower:
            with compilation_scope(self.compiler):
                self.source()
                outer = _ACTIVE.get()
                with self.assertRaisesRegex(RuntimeError, 'scope test'):
                    with compilation_scope(self.compiler):
                        self.source()
                        inner = _ACTIVE.get()
                        raise RuntimeError('scope test')
                self.assertIs(_ACTIVE.get(), outer)
                self.assertFalse(inner.active)
                self.assertFalse(inner.values)
                self.source()
                self.assertEqual(lower.call_count, 2)
                copied = copy_context()
                with ThreadPoolExecutor(max_workers=1) as workers:
                    workers.submit(copied.run, self.source).result()
                self.assertEqual(lower.call_count, 3)
                closed = copy_context()
            self.assertFalse(outer.active)
            self.assertFalse(outer.values)
            closed.run(self.source)
            self.source()
            self.assertEqual(lower.call_count, 5)
            self.assertIsNone(_ACTIVE.get())

    def test_disabled_custom_and_other_compilers_do_not_share(self):
        import aks.runtime as runtime
        class CustomCompiler(Compiler):
            pass
        custom = CustomCompiler.__new__(CustomCompiler)
        custom.identity = dict(self.compiler.identity)
        with patch.object(runtime, 'lower', wraps=runtime.lower) as lower:
            with compilation_scope(self.compiler, enabled=False):
                self.source()
                self.source()
            with compilation_scope(custom):
                self.source(custom)
                self.source(custom)
            with compilation_scope(self.compiler):
                other = offline_compiler()
                self.source()
                self.source(other)
                self.source(other)
                self.source()
            self.assertEqual(lower.call_count, 7)

    def test_failed_emission_is_not_cached(self):
        import aks.runtime as runtime
        with compilation_scope(self.compiler), patch.object(runtime, 'lower',
                side_effect=ValueError('bad lowering')) as lower:
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, 'bad lowering'):
                    self.source()
            self.assertEqual(lower.call_count, 2)
            self.assertFalse(_ACTIVE.get().values)

    def test_bounded_scope_evicts_and_keeps_metadata_independent(self):
        import aks.runtime as runtime
        kernels = [Kernel('bounded_source', input_tensor('x', (9, width)) + 1)
                   for width in (16, 32, 48)]
        expected = [self.source(kernel=k) for k in kernels]
        with patch.object(runtime, 'lower', wraps=runtime.lower) as lower:
            with compilation_scope(self.compiler, max_entries=2):
                state = _ACTIVE.get()
                for kernel, source in zip(kernels, expected):
                    self.assertEqual(self.source(kernel=kernel), source)
                    self.assertLessEqual(len(state.values), 2)
                self.assertEqual(lower.call_count, 3)
                altered = self.source(kernel=kernels[-1])
                altered[2]['kernel'].clear()
                self.assertEqual(self.source(kernel=kernels[-1]), expected[-1])
                self.assertEqual(lower.call_count, 3)
                self.assertEqual(self.source(kernel=kernels[0]), expected[0])
                self.assertEqual(lower.call_count, 4)
                self.assertEqual(len(state.values), 2)
            self.assertFalse(state.active)
            self.assertFalse(state.values)
        for value in (0, -1, True, 1.5, '2'):
            with self.assertRaisesRegex(ValueError, 'max_entries'):
                with compilation_scope(self.compiler, max_entries=value):
                    self.fail('accepted invalid reuse bound')

    def test_tuner_reuses_only_within_each_candidate(self):
        import aks.arm as arm
        import test_tuning as tuning_tests
        from aks import PreflightPolicy, TuningConfig
        fixture = tuning_tests.TuningTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        compiler = self.compiler
        def build(kernel, *, schedule, backend, target):
            compiler._source(kernel, backend, schedule, target)
            return fixture.build(kernel, schedule=schedule)
        compiler.build = build
        fixture.compiler, fixture.target = compiler, TARGET
        fixture.configs = tuple(TuningConfig(Schedule(matrix_engine='sve', tile=(1, 16, 1), vector_loop=m))
                                for m in ('split', 'split-full'))
        fixture.workspaces[16] = compiler.inspect(fixture.kernel, schedule=fixture.configs[0].schedule,
                                                target=TARGET).workspace_bytes
        with patch.object(arm, 'lower_sve', wraps=arm.lower_sve) as lower, \
             patch('aks.tuning.Target.host', return_value=TARGET):
            fixture.run_tune(preflight=PreflightPolicy())
            self.assertEqual(lower.call_count, 2)
            fixture.run_tune(preflight=PreflightPolicy())
            self.assertEqual(lower.call_count, 4)
        self.assertIsNone(_ACTIVE.get())


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeCompilationReuseTests(unittest.TestCase):
    def test_preflight_build_identical_artifacts_and_replay(self):
        import numpy as np
        import aks.arm as arm
        import aks.runtime as runtime
        import aks.shared_launch as shared
        from aks import (CpuTopology, OperatorBundle, PreflightPolicy, TuningConfig,
                         export_bundle, tune, restore_tuning)
        from aks.pool import NativePool

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'compilation-reuse'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root / 'cache')
            cpus = CpuTopology.host().select(2, policy='compact')
            x = input_tensor('x', (9, 19))
            pointwise = Kernel('scope_pointwise', x * 2 + 1)
            product = Kernel('scope_product', input_tensor('a', (33, 19)) @ input_tensor('b', (19, 17)))
            rng = np.random.default_rng(2026)
            with NativePool(2, cpus=cpus, compiler=compiler) as pool:
                cases = (
                    ('scalar', pointwise, Schedule(), runtime, 'lower'),
                    ('sve', pointwise, Schedule(matrix_engine='sve', tile=(1, 16, 1)), arm, 'lower_sve'),
                    ('parallel', pointwise, Schedule(matrix_engine='sve', tile=(1, 16, 1), threads=2), arm, 'lower_sve'),
                    ('shared', product, Schedule(matrix_engine='sme', tile=(16, 32, 32), threads=2,
                         task_rows=16, shared_packing=True, output_layout='strided'), shared, 'lower_shared'))
                for backend in ('llvm', 'c'):
                    for name, graph, schedule, module, function in cases:
                        arrays = {n.attr('name'): rng.normal(size=n.shape).astype('f4') for n in graph.inputs}
                        reference = lambda: (arrays['a'] @ arrays['b'],) if name == 'shared' else (arrays['x'] * 2 + 1,)
                        config = TuningConfig(schedule, backend)
                        options = dict(compiler=compiler, target=pool.target,
                            pool=pool if schedule.threads > 1 else None, reference=reference(),
                            rtol=1e-4, atol=1e-5, environment={'scope': 'candidate-source-reuse'})
                        control = compiler.build(graph, backend=backend, schedule=schedule, target=pool.target,
                                                 pool=options['pool'])
                        with patch.object(module, function, wraps=getattr(module, function)) as lower:
                            estimate = compiler.inspect(graph, backend=backend, schedule=schedule, target=pool.target)
                            expected_count = lower.call_count
                        with patch.object(module, function, wraps=getattr(module, function)) as lower:
                            result = tune(graph, arrays, (config,), preflight=PreflightPolicy(),
                                          rounds=2, repetitions=1, warmups=0, **options)
                            self.assertEqual(lower.call_count, expected_count)
                        children = lambda e: getattr(e, 'artifact_children', (e,))
                        self.assertEqual([(str(c.library), c.metadata) for c in children(control)],
                                         [(str(c.library), c.metadata) for c in children(result.executable)])
                        self.assertEqual(result.report['candidates'][0]['preflight'], estimate.to_dict())
                        path = root / (backend + '-' + name + '.json')
                        result.save(path)
                        for array in arrays.values(): array *= .5
                        options['reference'] = reference()
                        restored = restore_tuning(path, graph, arrays, (config,), **options)
                        np.testing.assert_allclose(restored.call()[0], options['reference'][0], rtol=1e-4, atol=1e-5)
                        bundle = root / (backend + '-' + name + '-bundle')
                        export_bundle(result.executable, bundle)
                        loaded = OperatorBundle(bundle).load(**({'pool': pool} if schedule.threads > 1 else {}))
                        np.testing.assert_allclose(loaded(**arrays)[0], options['reference'][0], rtol=1e-4, atol=1e-5)
                        self.assertIsNone(_ACTIVE.get())
                        print('COMPILATION_REUSE_PASS', backend, name, expected_count, flush=True)


if __name__ == '__main__':
    unittest.main()
