"""Compiled inspection reads saved contracts, never a new lowering."""

from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Schedule, Target
from aks.choice_artifact import ChoiceArtifact
from aks.jit import FunctionArtifact
from aks.plan_choice import StrideChoice
from aks.runtime import KernelArtifact
from test_auto_schedule import TARGET
import test_jit_function
import test_jit_composition


class CompiledReportTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_jit_function.JITFunctionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.compiler = self.fixture.compiler

    def inspect_saved(self, handle):
        with ExitStack() as stack:
            for name in ('build', 'compile', 'inspect', '_source', 'plan'):
                stack.enter_context(patch.object(self.compiler, name,
                    side_effect=AssertionError('inspection called compiler')))
            stack.enter_context(patch.object(Target, 'host',
                side_effect=AssertionError('inspection queried host')))
            report = handle.explain()
            json.dumps(report, allow_nan=False)
            return report

    def artifact(self, backend):
        function = self.fixture.wrap(test_jit_function.affine, backend=backend)
        bound, _, schema = function._bind((np.ones(19, 'f4'),), {})
        kernel, outputs = function._trace_bound(bound)
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
        _, _, metadata = self.compiler._source(kernel, backend, schedule, TARGET)
        artifact = KernelArtifact(kernel, 'unused-kernel.so', {'metadata': metadata})
        return FunctionArtifact(function, artifact, schema, outputs, schedule, backend)

    def test_saved_target_and_schedule_survive_owner_changes(self):
        for backend in ('c', 'llvm'):
            handle = self.artifact(backend)
            original = self.inspect_saved(handle)
            handle.function.target = None
            handle.function.schedule = Schedule()
            handle.function.backend = 'c' if backend == 'llvm' else 'llvm'
            self.assertEqual(self.inspect_saved(handle), original)
            self.assertEqual(original['source_sha256'],
                             handle.executable.metadata['metadata']['source_sha256'])
            self.assertEqual(original['target_requirements']['sve_bits'], 512)
            self.assertEqual(original['backend'], backend)
            original['schedule']['tile'] = [1, 1, 1]
            self.assertNotEqual(self.inspect_saved(handle), original)

    def test_unloaded_choice_reports_every_guard_and_fallback(self):
        for backend in ('c', 'llvm'):
            handle = self.artifact(backend)
            choice = ChoiceArtifact(StrideChoice((1,), (((0, 1),),)),
                                    (handle.executable, handle.executable))
            report = self.inspect_saved(replace(handle, executable=choice))
            self.assertEqual(report['kind'], 'choice')
            self.assertEqual(report['fallback'], 1)
            self.assertEqual(report['selector'], choice.selector.to_dict())
            self.assertEqual(len(report['branches']), 2)
            self.assertEqual(report['branches'][0]['source_sha256'],
                             report['branches'][1]['source_sha256'])

    def test_parallel_tasks_and_storage_are_retained(self):
        for backend in ('c', 'llvm'):
            schedule = Schedule(matrix_engine='sme', threads=2, task_rows=16,
                                output_layout='strided')
            handle = self.fixture.wrap(test_jit_function.matrix, backend=backend,
                schedule=schedule, pool=self.fixture.fixture.pool).compile(
                    np.ones((33, 7), 'f4'), np.ones((7, 19), 'f4'), np.ones(19, 'f4'))
            report = self.inspect_saved(handle)
            self.assertEqual(report['kind'], 'parallel')
            self.assertEqual(len(report['child_indices']), len(handle.executable.children))
            self.assertEqual(report['partition'], handle.executable.plan.to_dict())
            self.assertEqual(report['workspace_bytes'], handle.workspace_bytes)
            self.assertNotIn('shared_preparation', report)

    def test_shared_preparation_report(self):
        from test_shared_launch import SharedLaunchTests
        fixture = SharedLaunchTests()
        self.addCleanup(fixture.doCleanups)
        _, _, executable, _ = fixture.fixture()
        handle = replace(self.artifact('c'), executable=executable, schedule=executable.schedule)
        report = self.inspect_saved(handle)
        self.assertEqual(report['shared_preparation'], executable._shared[0].plan.to_dict())
        self.assertEqual(len(report['producers']['child_indices']), len(executable._shared[1]))
        self.assertEqual(len(report['child_indices']), len(executable.children))

    def test_composition_keeps_stage_bindings_and_storage(self):
        for backend in ('c', 'llvm'):
            handle = self.fixture.wrap(test_jit_composition.mlp, backend=backend,
                pool=self.fixture.fixture.pool).compile(*test_jit_composition.samples())
            report = self.inspect_saved(handle)
            self.assertEqual(report['kind'], 'composition')
            self.assertEqual(len(report['child_indices']), len(handle.executable.plan.stages))
            self.assertEqual(report['workspace_bytes'], handle.workspace_bytes)
            self.assertEqual(report['output_schema'], handle.output_schema)
            self.assertTrue(report['dependencies'])
            report['stage_bindings'][0]['outputs'].clear()
            self.assertTrue(self.inspect_saved(handle)['stage_bindings'][0]['outputs'])

    def test_closed_and_inherited_owners_reject_inspection(self):
        handle = self.artifact('llvm')
        with patch('os.getpid', return_value=handle.function._pid + 1):
            with self.assertRaisesRegex(RuntimeError, 'inherited across fork'):
                handle.explain()
        handle.function.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            handle.explain()


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeCompiledReportTests(unittest.TestCase):
    def test_bound_composition_report_uses_exported_program(self):
        from aks import jit, load_function
        from aks.runtime import Compiler
        compiler = Compiler()
        arrays = test_jit_composition.samples()
        for backend in ('c', 'llvm'):
            with jit(test_jit_composition.mlp, compiler=compiler, backend=backend) as function:
                compiled = function.compile(*arrays)
                self.assertEqual(compiled.explain()['kind'], 'composition')
                with compiled.prepare(*arrays) as prepared, tempfile.TemporaryDirectory() as directory:
                    prepared.export(Path(directory) / 'program')
                    with patch.object(Compiler, '__init__', side_effect=AssertionError('compiled')):
                        with load_function(Path(directory) / 'program') as loaded:
                            report = loaded._compiled.explain()
                            self.assertEqual(report['kind'], 'program')
                            self.assertEqual(report['program'], loaded._compiled.executable.data)
                            test_jit_composition.check_outputs(loaded(*arrays),
                                test_jit_composition.expected_mlp(*arrays))
                            report['program'].clear()
                            self.assertTrue(loaded._compiled.explain()['program'])

    def test_parallel_report_replay_and_compiler_free_reload(self):
        from aks import jit, load_function
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        arrays = (np.ones((33, 7), 'f4'), np.ones((7, 19), 'f4'), np.ones(19, 'f4'))
        expected = np.full((33, 19), 8, 'f4')
        with NativePool(2, compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                for shared in (False, True):
                    schedule = Schedule(matrix_engine='sme', threads=2, task_rows=16,
                                        shared_packing=shared, output_layout='strided')
                    with jit(test_jit_function.matrix, compiler=compiler, pool=pool,
                             backend=backend, schedule=schedule) as function:
                        compiled = function.compile(*arrays)
                        with patch.object(compiler, '_source', side_effect=AssertionError('lowered')):
                            report = compiled.explain()
                        self.assertEqual(report['workspace_bytes'], compiled.workspace_bytes)
                        self.assertEqual('shared_preparation' in report, shared)
                        np.testing.assert_array_equal(compiled(*arrays), expected)
                        with tempfile.TemporaryDirectory() as directory:
                            compiled.export(Path(directory) / 'bundle')
                            with patch.object(Compiler, '__init__', side_effect=AssertionError('compiled')):
                                with load_function(Path(directory) / 'bundle', pool=pool) as loaded:
                                    restored = loaded._compiled.explain()
                                    self.assertEqual(restored, report)
                                    np.testing.assert_array_equal(loaded(*arrays), expected)
        print('COMPILED_REPORT_NATIVE_PASS', flush=True)
