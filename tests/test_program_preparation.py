"""Packing candidates: resource budgets, complete-program selection and replay.

Portable stage callbacks model data dependencies, not native speed or packing
instructions. Scheduled tests supply that separate evidence.
"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import ConfirmationPolicy, ProgramTuningDatabase
from examples.reference_attention import plan_attention_backward, tune_attention, tune_attention_backward
from examples.reference_attention.attention import CompiledAttention
from examples.reference_attention.attention_backward import CompiledAttentionBackward
from examples.reference_attention.attention_preparation import _with_attention_preparations
from examples.reference_attention.attention_tuning import _AttentionVariant, _attention_variants
from aks.loop_preparation import LoopPreparationPlan, RegionPreparationPlan
from aks.program_preparation import _PackingVariant
from test_group import array_at
from test_sequence import FUNCTION
import test_attention
import test_attention_backward


class _Timer:
    evidence = dict(path='portable-reference-timer', sha256='0'*64, abi=1, clock='CLOCK_MONOTONIC_RAW')

    def __init__(self, compiler): pass

    def measure(self, call, repetitions):
        for _ in range(repetitions): call()
        return 10. if hasattr(call.graph, 'preparation_plan') else 20.


class ProgramPreparationTests(unittest.TestCase):
    def setUp(self):
        fixture = test_attention.AttentionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.compiler, self.pool = fixture, fixture.compiler, fixture.pool
        self.addCleanup(patch.stopall)
        self.packed, self.events, self.errors = {}, [], []
        owner = self

        class Binary:
            def __init__(self, spec, library, metadata):
                self.kernel, self.library, self.metadata = spec.program.kernel, Path(library), metadata
                self.workspace_bytes = spec.program.workspace_bytes
                self._check_target = lambda current=None: None
                if spec.role == 'prepare': self._preparation_inputs = tuple(metadata['metadata']['preparation_inputs'])

                def run(inputs, outputs, strides, workspace):
                    try:
                        owner.events.append((spec.role, self.kernel.name, workspace))
                        values, offset = {}, 0
                        for i, node in enumerate(self.kernel.inputs):
                            steps = tuple(strides[offset+j]*np.dtype(node.dtype.numpy_name).itemsize for j in range(len(node.shape)))
                            values[node.attr('name')] = array_at(inputs[i], node.shape, node.dtype.numpy_name, steps)
                            offset += len(node.shape)
                        if spec.role == 'prepare':
                            saved = owner.packed.setdefault(workspace, {})
                            for i in self._preparation_inputs:
                                name = self.kernel.inputs[i].attr('name')
                                saved[name] = values[name].copy()
                        else:
                            values.update(owner.packed.get(workspace, {}))
                            for i, (node, value) in enumerate(zip(self.kernel.outputs, self.kernel.interpret(**values))):
                                steps = tuple(strides[offset+j]*np.dtype(node.dtype.numpy_name).itemsize for j in range(len(node.shape)))
                                offset += len(node.shape)
                                array_at(outputs[i], node.shape, node.dtype.numpy_name, steps)[...] = value
                        return 0
                    except Exception as exc:
                        owner.errors.append(exc)
                        return 31
                self._call = FUNCTION(run)

        original_build = self.compiler.build
        def build(kernel, *, schedule, backend, target, **kwargs):
            executable = original_build(kernel, schedule=schedule, backend=backend, target=target, **kwargs)
            if schedule.threads == 1:
                _, _, metadata = self.compiler._source(kernel, backend, schedule, target)
                executable.metadata = dict(metadata=metadata)
            return executable
        patch.object(self.compiler, 'build', side_effect=build).start()
        patch.object(self.compiler, '_build_artifact', side_effect=lambda s, b, m: ('portable-stage.so', dict(metadata=m))).start()
        patch('aks.loop_preparation._StageBinary', Binary).start()
        for cls in (CompiledAttention, CompiledAttentionBackward, LoopPreparationPlan, RegionPreparationPlan):
            original = cls.prepare
            def prepare(instance, *args, _original=original, **kwargs):
                kwargs.update(buffer_checks='python', dispatch='ctypes')
                return _original(instance, *args, **kwargs)
            patch.object(cls, 'prepare', prepare).start()
        patch('aks.program_tuning._check_context').start()
        patch('aks.program_tuning._binaries', return_value=[dict(path='portable-stage.so', sha256='1'*64)]).start()
        patch('aks.native_timing.NativeTimer', _Timer).start()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.shapes = ((9, 3), (29, 3), (29, 2))
        self.plan = fixture.plan(self.shapes, tile=(3, 4), parallelism='regions', masked=True)
        self.values = test_attention.arrays(self.shapes)
        self.mask = np.ones((9, 29), bool)
        self.mask[0] = False
        self.outputs = (np.full(self.plan.output_shape, 917, 'f4'), np.full(self.plan.lse_shape, 917, 'f4'))

    def options(self, **kwargs):
        options = dict(compiler=self.compiler, pool=self.pool, mask=self.mask,
                       rtol=1e-3, atol=1e-4, environment={'memory': 'portable-test'},
                       rounds=2, repetitions=1, warmups=0, max_seconds=180,
                       policy=ConfirmationPolicy(reference_index=0, rounds=32))
        options.update(kwargs)
        return options

    def forward(self, **kwargs):
        return tune_attention(self.plan, *self.values, outputs=self.outputs,
            reference=test_attention.reference(*self.values, self.plan.scale, self.mask), **self.options(**kwargs))

    def test_forward_selection_repacking_and_winner_only_cache_restore(self):
        for execution in ('loop', 'regions'):
            with self.subTest(execution=execution), np.errstate(all='ignore'):
                database = ProgramTuningDatabase(self.root/(execution+'.sqlite3'))
                selected = self.forward(execution=execution, database=database)
                self.assertIsInstance(selected.configuration, _PackingVariant)
                rows = selected.report['candidates']
                self.assertEqual(selected.report['retained_workspace_bytes'], sum((r['workspace_bytes']+7)//8*8 for r in rows))
                for out in self.outputs: np.testing.assert_array_equal(out, 917)
                self.values[0][...] *= .5
                self.values[1][...] += .125
                self.events.clear()
                with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('cached choice timed')), \
                        patch.object(_PackingVariant, 'prepare', autospec=True, side_effect=_PackingVariant.prepare) as prepare:
                    restored = self.forward(execution=execution, database=database)
                    self.assertEqual(prepare.call_count, 1)
                self.assertTrue(restored.reused)
                self.assertEqual(selected.report, restored.report)
                self.assertTrue(any(e[0] == 'prepare' for e in self.events))
                for actual, expected in zip(restored.call(), test_attention.reference(*self.values, self.plan.scale, self.mask)):
                    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
                for out in self.outputs: out.fill(917)
        self.assertFalse(self.errors)

    def test_backward_current_saved_state_and_gradient_cache_restore(self):
        plan = plan_attention_backward(self.plan, compiler=self.compiler)
        saved = tuple(a.astype('f4') for a in test_attention.reference(*self.values, self.plan.scale, self.mask))
        gradient = np.ones(self.plan.output_shape, 'f4')
        outputs = tuple(np.full(s, 719, 'f4') for s in self.shapes)
        database = ProgramTuningDatabase(self.root/'backward.sqlite3')

        def search():
            return tune_attention_backward(plan, *self.values, *saved, gradient, outputs=outputs,
                reference=test_attention_backward.reference(*self.values, gradient, self.plan.scale, self.mask),
                **self.options(database=database, execution='regions'))
        with np.errstate(all='ignore'):
            original = search()
            self.assertIsInstance(original.configuration, _PackingVariant)
            self.values[0][...] *= .5
            gradient *= -.75
            for a, b in zip(saved, test_attention.reference(*self.values, self.plan.scale, self.mask)): a[...] = b
            with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('cache hit timed')): restored = search()
            self.assertTrue(restored.reused)
            for a in outputs: np.testing.assert_array_equal(a, 719)
            expected = test_attention_backward.reference(*self.values, gradient, self.plan.scale, self.mask)
            for a, b in zip(restored.call(), expected): np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-4)
        self.assertFalse(self.errors)

    def test_resource_skips_confirmation_and_failure_cleanup(self):
        original = _attention_variants(self.plan, 'loop', self.compiler)
        budget = sum((v.workspace_bytes+7)//8*8 for v in original)
        with np.errstate(all='ignore'):
            with patch.object(_PackingVariant, 'prepare', side_effect=AssertionError('budget skipped candidate prepared')):
                result = self.forward(execution='loop', workspace_limit=budget)
                self.assertEqual([r['status'] for r in result.report['candidates'][len(original):]], ['workspace-skipped']*len(original))
                self.forward(execution='loop', max_candidates=len(original))
            result = self.forward(execution='loop', policy=ConfirmationPolicy(reference_index=0, rounds=32, min_speedup=3))
            self.assertEqual(result.report['selected'], 0)
            database = ProgramTuningDatabase(self.root/'failure.sqlite3')
            def fail(*args):
                self.outputs[0].fill(0)
                raise RuntimeError('timer failure')
            with patch.object(_Timer, 'measure', side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, 'timer failure'): self.forward(execution='loop', database=database)
            for out in self.outputs: np.testing.assert_array_equal(out, 917)
            with database._connection() as connection:
                self.assertEqual(connection.execute('SELECT COUNT(*) FROM policies').fetchone()[0], 0)

    def test_exact_budget_views_and_preflight_rejection(self):
        values = dict(zip(('q', 'k', 'v'), self.values), mask=self.mask)
        variants = _with_attention_preparations((_AttentionVariant(self.plan, 'loop'),), values, self.outputs)
        self.assertEqual(len(variants), 2)
        packed = variants[1]
        self.assertEqual(packed.workspace_bytes, (self.plan.workspace_bytes+63)//64*64+packed.preparation.workspace_bytes)
        json.dumps(packed.to_dict())
        backing = np.full(packed.workspace_bytes+128, 165, 'u1')
        workspace = backing[64:-64]
        prepared = packed.prepare(self.compiler, self.pool, values, self.outputs, workspace)
        self.assertTrue(np.shares_memory(prepared.graph.preparation_workspace, workspace))
        self.assertEqual(prepared.graph.preparation_workspace.nbytes, packed.preparation.workspace_bytes)
        np.testing.assert_array_equal(backing[:64], 165)
        np.testing.assert_array_equal(backing[-64:], 165)
        for invalid in (workspace[:-1], workspace.astype('f4'), workspace[::2]):
            with self.assertRaises(ValueError): packed.prepare(self.compiler, self.pool, values, self.outputs, invalid)
        first = packed.preparation.members[0]
        bad = replace(packed, preparation=replace(packed.preparation, members=(replace(first, hoisted_regions=0),)))
        with patch.object(self.compiler, '_build_artifact', side_effect=AssertionError('compiled mismatched preflight')):
            with self.assertRaisesRegex(ValueError, 'differs'): bad.prepare(self.compiler, self.pool, values, self.outputs, workspace)
        with prepared.graph._original_preparation_loop._claim_all():
            with self.assertRaisesRegex(RuntimeError, 'already in use'): prepared()


if __name__ == '__main__': unittest.main()
