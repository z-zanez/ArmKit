"""Inspection must describe the tasks and storage that native compilation uses."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import BlockPolicy, Kernel, Schedule, input_tensor
from aks.compiler_pipeline import plan_source
from aks.partition import partition
from test_auto_schedule import TARGET, offline_compiler


class ExecutionPlanTests(unittest.TestCase):
    def setUp(self):
        self.compiler = offline_compiler()
        self.graph = Kernel('partitioned', input_tensor('x', (133, 35)) * .5)
        self.schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), threads=4,
                                 task_rows=32, task_policy='static')

    def test_parallel_plan_matches_child_sources_and_workspace(self):
        for backend in ('c', 'llvm'):
            with patch('aks.target.Target.host', side_effect=AssertionError('host query')), \
                    patch('subprocess.run', side_effect=AssertionError('compiler invoked')):
                report = self.compiler.plan(self.graph, target=TARGET, schedule=self.schedule, backend=backend)
            estimate = self.compiler.inspect(self.graph, target=TARGET, schedule=self.schedule, backend=backend)
            self.assertEqual(report['workspace_bytes'], estimate.workspace_bytes)
            self.assertEqual(report['workers'], 4)
            self.assertEqual(len(report['partition']['tasks']), estimate.task_count)
            self.assertEqual(json.loads(json.dumps(report)), report)
            for task in partition(self.graph, self.schedule).tasks:
                _, _, metadata = self.compiler._source(task.kernel, backend,
                                                       self.schedule.child_schedule(), TARGET)
                child = report['children'][task.kernel.digest]
                self.assertEqual(child['source_sha256'], metadata['source_sha256'])
                self.assertEqual(child['block_plan'], metadata['block_plan'])

    def test_shared_preparation_obeys_pipeline_policy(self):
        graph = Kernel('shared_product', input_tensor('a', (33, 129), 'i8') @
                       input_tensor('b', (129, 35), 'i8'))
        schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32), threads=4, task_rows=16,
                            shared_packing=True, output_layout='strided', k_pipeline=True,
                            reduction_unroll=4, load_ahead=2)
        report = self.compiler.plan(graph, target=TARGET, schedule=schedule,
                                    policy=BlockPolicy(pipeline=1))
        self.assertTrue(report['stages'])
        self.assertEqual(report['workspace_bytes'], report['shared_preparation']['workspace_bytes'])
        for stage in report['stages']:
            self.assertEqual(stage['origin_block_plan']['policy']['pipeline'], 1)
            self.assertEqual(stage['workspace_bytes'], report['workspace_bytes'])
            self.assertFalse(stage['schedule'].get('k_pipeline', False))

    def test_composition_reports_real_dependencies_and_storage(self):
        a, b = input_tensor('a', (17, 32)), input_tensor('b', (32, 48))
        c = input_tensor('c', (48, 19))
        graph = Kernel('stages', (a @ b).relu() @ c)
        for backend in ('c', 'llvm'):
            _, composition = plan_source(graph, self.compiler, TARGET, backend, None,
                                          workers=4, allow_host_queries=False)
            report = self.compiler.plan(graph, target=TARGET, backend=backend, workers=4)
            self.assertEqual(report['kind'], 'composition')
            self.assertEqual(report['workspace_bytes'], composition.workspace_bytes)
            self.assertEqual(len(report['stages']), len(composition.stages))
            self.assertTrue(report['dependencies'])
            self.assertTrue(report['intermediates'])
            self.assertEqual(report['intermediate_bytes'] + report['scratch_bytes'], report['workspace_bytes'])
            self.assertEqual(json.loads(json.dumps(report)), report)

    def test_invalid_worker_budget(self):
        for workers in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                self.compiler.plan(self.graph, target=TARGET, workers=workers)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class ExecutionPlanNativeTests(unittest.TestCase):
    def test_shared_policy_native_reload_matches_inspection(self):
        import numpy as np
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'execution-plan'
        compiler = Compiler(cache_dir=root / 'cache')
        graph = Kernel('shared_product', input_tensor('a', (33, 129), 'i8') @
                       input_tensor('b', (129, 35), 'i8'))
        schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32), threads=4, task_rows=16,
            shared_packing=True, output_layout='strided', k_pipeline=True, reduction_unroll=4,
            load_ahead=2, _block_policy=BlockPolicy(pipeline=1))
        rng = np.random.default_rng(301026)
        a = rng.integers(-4, 5, (33, 129), dtype='i1')
        b = rng.integers(-4, 5, (129, 35), dtype='i1')
        cpus = CpuTopology.host().select(4, policy='single-numa')
        with NativePool(4, cpus=cpus, compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                report = compiler.plan(graph, target=pool.target, schedule=schedule, backend=backend)
                executable = compiler.build(graph, target=pool.target, schedule=schedule, backend=backend, pool=pool)
                self.assertEqual(executable.workspace_bytes, report['workspace_bytes'])
                self.assertEqual([b.metadata['metadata']['source_sha256'] for b in executable.artifact_children],
                                 [s['source_sha256'] for s in report['stages']])
                path = export_bundle(executable, root / backend)
                with patch.object(Compiler, 'build', side_effect=AssertionError('recompiled')):
                    loaded = OperatorBundle(path).load(pool=pool)
                    for scale in (1, -1):
                        a *= scale
                        expected = a.astype('i4') @ b.astype('i4')
                        for entry in (executable, loaded):
                            np.testing.assert_array_equal(entry(a=a, b=b)[0], expected)
