"""Backward selection, current saved state and shared ownership/cache rules."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import ConfirmationPolicy, ProgramTuningDatabase
from examples.reference_attention import plan_attention_backward, tune_attention_backward
from examples.reference_attention.attention_backward import CompiledAttentionBackward
from test_attention import arrays, reference as forward_reference
from test_attention_backward import reference
import test_attention_backward


class FakeTimer:
    evidence = dict(path='unit-test-timer', sha256='0'*64, abi=1, clock='CLOCK_MONOTONIC_RAW')

    def __init__(self, compiler): pass

    def measure(self, call, repetitions):
        for _ in range(repetitions): call()
        return 10. if any('score_probability' in e.kernel.name for e in call.graph._executables) else 20.


class BackwardTuningTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_attention_backward.AttentionBackwardTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.compiler, self.pool = self.fixture.compiler, self.fixture.pool
        self.addCleanup(patch.stopall)
        patch('aks.program_tuning._check_context').start()
        patch('aks.native_timing.NativeTimer', FakeTimer).start()
        patch('aks.program_tuning._binaries', return_value=[dict(path='unit-test-kernel', sha256='1'*64)]).start()
        original = CompiledAttentionBackward.prepare
        def prepare(executable, *args, **kwargs):
            kwargs.update(buffer_checks='python', dispatch='ctypes')
            return original(executable, *args, **kwargs)
        patch.object(CompiledAttentionBackward, 'prepare', prepare).start()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.shapes = ((5, 3), (9, 3), (9, 2))
        self.forward, self.plan = self.fixture.plans(self.shapes, tile=(3, 4), masked=True, causal=True)
        self.values = arrays(self.shapes)
        self.mask = np.ones((5, 9), bool)
        self.mask[0] = False
        self.saved = tuple(x.astype('f4') for x in forward_reference(*self.values, self.forward.scale, self.mask, True))
        self.gradient = np.ones(self.forward.output_shape, 'f4')
        self.outputs = tuple(np.full(shape, 917, 'f4') for shape in self.shapes)

    def run_search(self, **overrides):
        options = dict(compiler=self.compiler, pool=self.pool, mask=self.mask, outputs=self.outputs,
            reference=reference(*self.values, self.gradient, self.forward.scale, self.mask, True),
            rtol=1e-3, atol=1e-4, environment={'memory': 'unit-test'}, rounds=2, repetitions=1,
            warmups=0, max_seconds=120, policy=ConfirmationPolicy(reference_index=0, rounds=32))
        options.update(overrides)
        return tune_attention_backward(self.plan, *self.values, *self.saved, self.gradient, **options)

    def test_selection_and_changed_saved_state_cache_hit(self):
        database = ProgramTuningDatabase(self.root/'backward.sqlite3')
        original = self.run_search(database=database)
        self.assertEqual(original.report['selected'], 1)
        self.assertTrue(original.report['confirmation']['summary']['accepted'])
        for output in self.outputs: np.testing.assert_array_equal(output, 917)
        self.values[0][...] *= .5
        self.gradient[...] *= -.75
        self.mask[1] = False
        for output, actual in zip(self.saved, forward_reference(*self.values, self.forward.scale, self.mask, True)):
            output[...] = actual
        with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('cached program timed')):
            restored = self.run_search(database=database)
        self.assertTrue(restored.reused)
        self.assertEqual(restored.report, original.report)
        for actual, expected in zip(restored.call(), reference(*self.values, self.gradient, self.forward.scale, self.mask, True)):
            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)

    def test_budget_confirmation_and_bad_contracts(self):
        result = self.run_search(workspace_limit=self.plan.workspace_bytes)
        self.assertEqual(result.report['selected'], 0)
        self.assertEqual(result.report['candidates'][1]['status'], 'workspace-skipped')
        result = self.run_search(policy=ConfirmationPolicy(reference_index=0, rounds=32, min_speedup=3))
        self.assertEqual(result.report['selected'], 0)
        for options in (dict(mask=None), dict(execution='regions'), dict(workspace_limit=0),
                        dict(outputs=(self.values[0], *self.outputs[1:]))):
            with self.assertRaises((ValueError, RuntimeError)): self.run_search(**options)

    def test_failures_restore_outputs_without_publishing(self):
        db = ProgramTuningDatabase(self.root/'failed.sqlite3')
        def fail(*args):
            for output in self.outputs: output[...] = 3
            raise RuntimeError('timer failed')
        with patch.object(FakeTimer, 'measure', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'timer failed'): self.run_search(database=db)
        for output in self.outputs: np.testing.assert_array_equal(output, 917)
        with db._connection() as connection:
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM policies').fetchone()[0], 0)

    def test_empty_keys_and_fused_input_plan(self):
        from examples.reference_attention.attention_backward import _fuse_backward_scores
        self.plan = _fuse_backward_scores(self.plan, self.compiler)
        self.assertEqual(len(self.run_search().report['candidates']), 2)
        self.shapes = ((5, 3), (0, 3), (0, 2))
        self.values = arrays(self.shapes)
        self.forward, self.plan = self.fixture.plans(self.shapes, tile=(3, 4), masked=True, causal=True)
        self.mask = np.ones((5, 0), bool)
        self.saved = tuple(x.astype('f4') for x in forward_reference(*self.values, self.forward.scale, self.mask, True))
        self.outputs = tuple(np.full(s, 917, 'f4') for s in self.shapes)
        self.assertEqual(len(self.run_search().report['candidates']), 1)


if __name__ == '__main__': unittest.main()
