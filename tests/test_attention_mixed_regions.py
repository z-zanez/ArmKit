"""Native mixed-precision score/recurrence fusion and shared program selection."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import ConfirmationPolicy, CpuTopology, ProgramTuningDatabase, Schedule, bfloat16_dtype
from examples.reference_attention import plan_attention, plan_attention_backward, tune_attention
from examples.reference_attention.attention import _fuse_score_regions
from examples.reference_attention.attention_preparation import _with_attention_preparations
from examples.reference_attention.attention_tuning import _attention_variants
from aks.pool import NativePool
from aks.runtime import Compiler
from test_attention import arrays, reference
from test_attention_backward import reference as backward_reference


def plan(compiler, pool, shapes, dtype, backend, parallelism, tile_n):
    inner_workers = 1 if parallelism == 'regions' else 2
    matrix = Schedule(matrix_engine='sme', tile=(16, 32, 32), output_layout='strided',
                      threads=inner_workers, task_rows=16 if inner_workers > 1 else 0,
                      bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
    return plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2,
                          dtype=dtype, backend=backend, parallelism=parallelism,
                          tile=(16, tile_n), scale=.125, masked=True, causal=True,
                          matrix_schedule=matrix)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeMixedAttentionTests(unittest.TestCase):
    def test_forward_modes_mixed_tails_and_backward(self):
        compiler = Compiler()
        shapes = ((1, 17, 7), (2, 65, 7), (65, 5))
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for dtype in ('f16', 'bf16'):
                storage = bfloat16_dtype() if dtype == 'bf16' else 'f2'
                values = tuple(x[..., ::-1] for x in arrays(shapes, storage))
                mask = np.ones((17, 65), bool)[:, ::-1]
                mask[0] = False
                for backend in ('llvm', 'c'):
                    for parallelism, mode, tile_n in (('tiles', 'graph', 32), ('tiles', 'loop', 32),
                                                     ('regions', 'regions', 32), ('regions', 'regions', 64)):
                        base = plan(compiler, pool, shapes, dtype, backend, parallelism, tile_n)
                        fused = _fuse_score_regions(base, compiler)
                        self.assertTrue(fused.separated_kernels)
                        outputs = (np.empty(fused.output_shape, 'f4')[..., ::-1],
                                   np.empty(fused.lse_shape, 'f4')[..., ::-1])
                        work = np.full(fused.workspace_bytes+128, 165, 'u1')
                        call = fused.build(compiler, pool=pool).prepare(*values, mask=mask,
                            outputs=outputs, workspace=work[64:-64], execution=mode,
                            buffer_checks='native', dispatch='native')
                        for replay in range(2):
                            if replay:
                                values[0][...] = values[0].astype('f4') * .5
                            for actual, expected in zip(call(), reference(*values, .125, mask, True)):
                                np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
                            np.testing.assert_array_equal(work[:64], 165)
                            np.testing.assert_array_equal(work[-64:], 165)
                        if mode == 'loop':
                            dy = np.ones(fused.output_shape, 'f4')
                            backward = plan_attention_backward(fused, compiler=compiler)
                            back = backward.build(compiler, pool=pool).prepare(*values, *outputs, dy,
                                mask=mask, execution='loop', buffer_checks='native', dispatch='native')
                            for actual, expected in zip(back(), backward_reference(*values, dy, .125, mask, True)):
                                np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)
                        print('MIXED_ATTENTION_PASS', dtype, backend, mode, tile_n, flush=True)

    def test_program_selection_and_changed_input_cache(self):
        compiler = Compiler()
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'program-tuning'
        root.mkdir(parents=True, exist_ok=True)
        shapes = ((33, 17), (65, 17), (65, 13))
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for dtype in ('f16', 'bf16'):
                storage = bfloat16_dtype() if dtype == 'bf16' else 'f2'
                for backend in ('llvm', 'c'):
                    values = tuple(x[..., ::-1] for x in arrays(shapes, storage))
                    mask = np.ones((33, 65), bool)[:, ::-1]
                    mask[0] = False
                    base = plan(compiler, pool, shapes, dtype, backend, 'regions', 32)
                    outputs = (np.full(base.output_shape, 1234, 'f4'), np.full(base.lse_shape, 1234, 'f4'))
                    name = backend + '-' + dtype
                    options = dict(compiler=compiler, pool=pool, mask=mask, outputs=outputs,
                        reference=reference(*values, .125, mask, True), rtol=1e-3, atol=1e-4,
                        database=ProgramTuningDatabase(root / (name+'.sqlite3')),
                        environment={'memory': 'default-first-touch'}, rounds=4, repetitions=8,
                        warmups=1, policy=ConfirmationPolicy(reference_index=0, rounds=32), max_seconds=600)
                    result = tune_attention(base, *values, **options)
                    originals = _attention_variants(base, 'regions', compiler)
                    self.assertEqual(len(originals), 2)
                    inputs = dict(zip(('q', 'k', 'v'), values), mask=mask)
                    variants = _with_attention_preparations(originals, inputs, outputs)
                    self.assertEqual([r['status'] for r in result.report['candidates']],
                                     ['measured']*len(variants))
                    result.save(root / (name+'.json'))
                    for output in outputs:
                        np.testing.assert_array_equal(output, 1234)
                    values[0][...] = values[0].astype('f4') * .5
                    mask[1] = False
                    options['reference'] = reference(*values, .125, mask, True)
                    with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('cache retimed')):
                        hit = tune_attention(base, *values, **options)
                    self.assertTrue(hit.reused)
                    for actual, expected in zip(hit.call(), options['reference']):
                        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
                    print('MIXED_ATTENTION_TUNING_PASS', name, result.report['selected'],
                          result.report['confirmation']['summary'], flush=True)


if __name__ == '__main__': unittest.main()
