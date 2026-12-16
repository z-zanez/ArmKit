"""Normal source calls reuse the existing mixed-engine compiler and runtime."""

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Schedule, jit, nn
import test_jit_function


def attention(q, k, v, scale=.25):
    return nn.softmax((q @ k.T) * scale) @ v


def mlp(x, a, b, bias):
    hidden = ((x + 1) @ a + bias).relu()
    return hidden @ b, [hidden.sum(1), hidden]


def samples():
    rng = np.random.default_rng(692)
    return tuple(rng.normal(size=s).astype('f4') / 4 for s in ((5, 7), (7, 11), (11, 3), (11,)))


def expected_mlp(x, a, b, bias):
    hidden = np.maximum((x.astype('f8')+1) @ a.astype('f8') + bias, 0)
    return hidden @ b.astype('f8'), [hidden.sum(1), hidden]


def check_outputs(actual, expected):
    for a, b in ((actual[0], expected[0]), *zip(actual[1], expected[1])):
        np.testing.assert_allclose(a, b, rtol=3e-5, atol=3e-5)


class JITCompositionTests(unittest.TestCase):
    def setUp(self):
        fixture = test_jit_function.JITFunctionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture

    def test_source_mlp_cache_replay_and_structure(self):
        for backend in ('llvm', 'c'):
            function = self.fixture.wrap(mlp, backend=backend, pool=self.fixture.fixture.pool)
            arrays = samples()
            compiled = function.compile(*arrays)
            self.assertIsNone(compiled.schedule)
            self.assertEqual([s.matrix_engine for s in compiled.stage_schedules], ['sme', 'sme'])
            # The private x + 1 producer is fused into the first matrix stage.
            self.assertTrue(any(n.op == 'add' and n.shape == arrays[0].shape
                                for n in compiled.executable.plan.stages[0].kernel.nodes))
            self.assertIs(function.compile(*arrays), compiled)
            prepared = compiled.prepare(*arrays)
            with patch.object(self.fixture.compiler, 'build', side_effect=AssertionError('recompiled')):
                for _ in range(2):
                    check_outputs(prepared(), expected_mlp(*arrays))
                    arrays[0][...] *= .5
            self.assertEqual(len(prepared.program_bindings), len(compiled.input_names)+3)
            self.assertGreater(compiled.workspace_bytes, 0)
            with self.assertRaisesRegex(ValueError, 'prepare'):
                compiled.export('not-created')
            with patch('aks.function_bundle.export_function', return_value='program') as export:
                self.assertEqual(prepared.export('not-created'), 'program')
                export.assert_called_once_with(compiled, 'not-created', prepared=prepared)
            with patch('os.getpid', return_value=os.getpid()+1):
                with self.assertRaisesRegex(RuntimeError, 'inherited across fork'):
                    prepared.export('not-created')

    def test_explicit_schedule_keeps_direct_path(self):
        arrays = samples()
        for options in ({'schedule': Schedule()}, {'pool': self.fixture.fixture.pool, 'schedule': Schedule()}):
            compiled = self.fixture.wrap(mlp, **options).compile(*arrays)
            self.assertIsNotNone(compiled.schedule)
            check_outputs(compiled(*arrays), expected_mlp(*arrays))

    def test_outputs_workspace_and_metadata_guards(self):
        arrays = samples()
        compiled = self.fixture.wrap(mlp, pool=self.fixture.fixture.pool).compile(*arrays)
        output = (np.empty((5, 3), 'f4'), [np.empty(5, 'f4'), np.empty((5, 11), 'f4')])
        workspace = np.empty(compiled.workspace_bytes//8, 'u8').view('u1')
        call = compiled.prepare(*arrays, outputs=output, workspace=workspace)
        self.assertIs(call()[0], output[0])
        check_outputs(call.outputs, expected_mlp(*arrays))
        workspace.shape = (1, workspace.size)
        with self.assertRaisesRegex(ValueError, 'metadata'): call()

    def test_attention_plans_both_backends(self):
        arrays = samples()
        q, k, v = arrays[0], arrays[0][:3], arrays[2][:3]
        score = (q.astype('f8') @ k.astype('f8').T) * .25
        probability = np.exp(score-score.max(1, keepdims=True))
        probability /= probability.sum(1, keepdims=True)
        for backend in ('llvm', 'c'):
            compiled = self.fixture.wrap(attention, backend=backend, pool=self.fixture.fixture.pool).compile(q, k, v)
            self.assertEqual([s.matrix_engine for s in compiled.stage_schedules], ['sme', 'sme'])
            self.assertTrue(any(n.op == 'exp' for n in compiled.executable.plan.stages[0].kernel.nodes))
            np.testing.assert_allclose(compiled(q, k, v), probability @ v, rtol=3e-5, atol=3e-5)

    def test_partition_failure_preserves_direct_but_build_failure_is_not_hidden(self):
        arrays = samples()
        function = self.fixture.wrap(mlp, pool=self.fixture.fixture.pool)
        with patch('aks.composition.plan_composition', side_effect=NotImplementedError('unsupported contract')):
            compiled = function.compile(*arrays)
        self.assertIsNotNone(compiled.schedule)
        check_outputs(compiled(*arrays), expected_mlp(*arrays))
        function = self.fixture.wrap(mlp, pool=self.fixture.fixture.pool)
        with patch('aks.composition.CompositionPlan.build', side_effect=RuntimeError('build failed')):
            with self.assertRaisesRegex(RuntimeError, 'build failed'): function.compile(*arrays)
        self.assertFalse(function._compiled)
        with patch('aks.auto_schedule._default_schedule', return_value=None):
            compiled = function.compile(*arrays)
        self.assertIsNone(compiled.schedule)
        check_outputs(compiled(*arrays), expected_mlp(*arrays))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm execution')
class NativeJITCompositionTests(unittest.TestCase):
    def test_compound_source_replay_export_and_no_compiler_load(self):
        from aks import ProgramBundle, Target
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler, target = Compiler(), Target.host()
        with NativePool(2, compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                arrays = samples()
                function = jit(mlp, compiler=compiler, target=target, backend=backend, pool=pool)
                compiled = function.compile(*arrays)
                self.assertIsNone(compiled.schedule)
                prepared = compiled.prepare(*arrays)
                for _ in range(3):
                    check_outputs(prepared(), expected_mlp(*arrays))
                    arrays[0][...] *= .5
                source = compiled.get_kernel_source()
                self.assertIn('llvm.aarch64.sme.mopa.nxv4f32' if backend == 'llvm' else 'svmopa_za32_f32', source)
                with tempfile.TemporaryDirectory() as directory:
                    destination = Path(directory)/'program'
                    prepared.export(destination)
                    bindings = {name: array.copy() for name, array in prepared.program_bindings}
                    with patch.object(Compiler, '__init__', side_effect=AssertionError('constructed compiler')), \
                         patch.object(Compiler, 'build', side_effect=AssertionError('compiled on load')):
                        with ProgramBundle(destination).prepare(bindings, pool=pool) as deployed:
                            deployed()
                            check_outputs((bindings['_aks_output_0'], [bindings['_aks_output_1'], bindings['_aks_output_2']]),
                                          expected_mlp(*arrays))
                q, k, v = arrays[0], arrays[0][:3], arrays[2][:3]
                program = jit(attention, compiler=compiler, target=target, backend=backend, pool=pool)
                score = (q.astype('f8') @ k.astype('f8').T) * .25
                probability = np.exp(score - score.max(1, keepdims=True))
                probability /= probability.sum(1, keepdims=True)
                np.testing.assert_allclose(program(q, k, v), probability @ v.astype('f8'), rtol=3e-5, atol=3e-5)
                print('NATIVE_JIT_COMPOSITION_PASS', backend, flush=True)


if __name__ == '__main__': unittest.main()
