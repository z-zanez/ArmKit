"""Native backward score fusion and whole-program search."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import ConfirmationPolicy, CpuTopology, ProgramTuningDatabase, Schedule, bfloat16_dtype
from examples.reference_attention import plan_attention, plan_attention_backward, tune_attention_backward
from examples.reference_attention.attention_backward import _fuse_backward_scores
from examples.reference_attention.attention_backward_tuning import _BackwardVariant
from examples.reference_attention.attention_preparation import _with_attention_preparations
from aks.pool import NativePool
from aks.runtime import Compiler
from test_attention import arrays
from test_attention_backward import reference


def plans(shapes, dtype, backend, mode, compiler, pool):
    options = {}
    if dtype == 'bf16':
        workers = 1 if mode == 'regions' else 2
        options['matrix_schedule'] = Schedule(matrix_engine='sme', output_layout='strided',
            bf16_mode='sme-standard', threads=workers, task_rows=16 if workers > 1 else 0)
    forward = plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2, dtype=dtype,
        backend=backend, tile=(16, 64), masked=True, causal=True, scale=.125,
        parallelism='regions' if mode == 'regions' else 'tiles', **options)
    return forward, plan_attention_backward(forward, compiler=compiler)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeBackwardFusionTests(unittest.TestCase):
    def test_modes_broadcast_precision_strides_and_replay(self):
        compiler = Compiler()
        shapes = ((1, 17, 7), (2, 65, 7), (65, 5))
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for dtype in ('f32', 'f16', 'bf16'):
                storage = bfloat16_dtype() if dtype == 'bf16' else ('f4' if dtype == 'f32' else 'f2')
                for backend in ('llvm', 'c'):
                    for mode in ('graph', 'loop', 'regions'):
                        values = tuple(x[..., ::-1] for x in arrays(shapes, storage))
                        mask = np.ones((17, 65), bool)[:, ::-1]
                        mask[0] = False
                        forward, base = plans(shapes, dtype, backend, mode, compiler, pool)
                        fused = _fuse_backward_scores(base, compiler)
                        self.assertTrue(fused.separated_kernels)
                        self.assertFalse(any(s.key[0] == 'score' for s in fused.kernels))
                        fwd = forward.build(compiler, pool=pool).prepare(*values, mask=mask, execution=mode,
                            buffer_checks='native', dispatch='native')
                        dy = np.ones(forward.output_shape, 'f4')[..., ::-1]
                        outputs = tuple(np.empty(s, 'f4')[..., ::-1] for s in shapes)
                        workspace = np.full(fused.workspace_bytes+128, 165, 'u1')
                        back = fused.build(compiler, pool=pool).prepare(*values, *fwd.outputs, dy,
                            mask=mask, outputs=outputs, workspace=workspace[64:-64], execution=mode,
                            buffer_checks='native', dispatch='native')
                        for replay in range(2):
                            fwd()
                            for output in outputs: output[...] = 1234
                            for actual, expected in zip(back(), reference(*values, dy, .125, mask, True)):
                                np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)
                            np.testing.assert_array_equal(workspace[:64], 165)
                            np.testing.assert_array_equal(workspace[-64:], 165)
                            values[0][...] *= .5
                            dy[...] *= -.75
                            mask[1] = False
                        print('BACKWARD_FUSION_PASS', dtype, backend, mode, flush=True)

    def test_complete_backward_selection_and_cache(self):
        compiler = Compiler()
        shapes = ((33, 17), (65, 17), (65, 13))
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'program-tuning'
        root.mkdir(parents=True, exist_ok=True)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for dtype in ('f32', 'f16', 'bf16'):
                storage = bfloat16_dtype() if dtype == 'bf16' else ('f4' if dtype == 'f32' else 'f2')
                for backend in ('llvm', 'c'):
                    values = tuple(x[..., ::-1] for x in arrays(shapes, storage))
                    mask = np.ones((33, 65), bool)[:, ::-1]
                    mask[0] = False
                    forward, base = plans(shapes, dtype, backend, 'regions', compiler, pool)
                    fwd = forward.build(compiler, pool=pool).prepare(*values, mask=mask, execution='regions',
                        buffer_checks='native', dispatch='native')
                    fwd()
                    dy = np.ones(forward.output_shape, 'f4')
                    outputs = tuple(np.full(s, 1234, 'f4') for s in shapes)
                    name = backend+'-'+dtype
                    options = dict(compiler=compiler, pool=pool, mask=mask, outputs=outputs,
                        reference=reference(*values, dy, .125, mask, True), rtol=2e-3, atol=2e-4,
                        database=ProgramTuningDatabase(root/(name+'.sqlite3')),
                        environment={'memory': 'default-first-touch'}, rounds=4, repetitions=8, warmups=1,
                        policy=ConfirmationPolicy(reference_index=0, rounds=32), max_seconds=600)
                    result = tune_attention_backward(base, *values, *fwd.outputs, dy, **options)
                    originals = tuple(_BackwardVariant(p, 'regions') for p in
                                      (base, _fuse_backward_scores(base, compiler)))
                    inputs = dict(zip(('q', 'k', 'v'), values), mask=mask,
                                  output=fwd.outputs[0], logsumexp=fwd.outputs[1], gradient=dy)
                    variants = _with_attention_preparations(originals, inputs, outputs)
                    self.assertEqual([r['status'] for r in result.report['candidates']],
                                     ['measured']*len(variants))
                    result.save(root/(name+'.json'))
                    for output in outputs: np.testing.assert_array_equal(output, 1234)
                    values[0][...] *= .5
                    dy[...] *= -.75
                    mask[1] = False
                    fwd()
                    options['reference'] = reference(*values, dy, .125, mask, True)
                    with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('cache retimed')):
                        hit = tune_attention_backward(base, *values, *fwd.outputs, dy, **options)
                    self.assertTrue(hit.reused)
                    for actual, expected in zip(hit.call(), options['reference']):
                        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)
                    print('BACKWARD_TUNING_PASS', name, result.report['selected'],
                          result.report['confirmation']['summary'], flush=True)


if __name__ == '__main__': unittest.main()
