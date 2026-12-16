"""Native compiler-owned score geometry and complete-program selection."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import ConfirmationPolicy, CpuTopology, ProgramTuningDatabase
from examples.reference_attention import plan_attention, plan_attention_backward, tune_attention
from examples.reference_attention.attention_tuning import _attention_variants
from examples.reference_attention.attention_preparation import _with_attention_preparations
from aks.pool import NativePool
from aks.runtime import Compiler
from test_attention import arrays, reference
from test_attention_backward import reference as backward_reference


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeAttentionGeometryTests(unittest.TestCase):
    def test_wide_geometry_runtime_backward_and_replay(self):
        compiler = Compiler()
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            lanes = pool.target.sme_bits // 32
            for dtype in ('f32', 'f16'):
                for backend in ('llvm', 'c'):
                    for mode, width in (('graph', 3*lanes), ('loop', 4*lanes), ('regions', 4*lanes)):
                        shapes = ((1, 17, 7), (2, 2*width+1, 7), (2*width+1, 5))
                        values = tuple(x[..., ::-1] for x in arrays(shapes, 'f4' if dtype == 'f32' else 'f2'))
                        mask = np.ones((17, 2*width+1), bool)[:, ::-1]
                        mask[0] = False
                        mask[1, :width] = False
                        base = plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2,
                            dtype=dtype, backend=backend, parallelism='regions' if mode == 'regions' else 'tiles',
                            tile=(16, width), scale=.125, masked=True)
                        variants = _attention_variants(base, mode, compiler)
                        self.assertEqual(len(variants), 3)
                        full = variants[-1].plan
                        self.assertFalse(any(s.key[0] == 'score' for s in full.kernels))
                        outputs = (np.empty(full.output_shape, 'f4')[..., ::-1], np.empty(full.lse_shape, 'f4')[..., ::-1])
                        workspace = np.full(full.workspace_bytes+128, 165, 'u1')
                        call = full.build(compiler, pool=pool).prepare(*values, mask=mask,
                            outputs=outputs, workspace=workspace[64:-64], execution=mode,
                            dispatch='native', buffer_checks='native')
                        for replay in range(2):
                            for actual, expected in zip(call(), reference(*values, .125, mask)):
                                np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
                            np.testing.assert_array_equal(workspace[:64], 165)
                            np.testing.assert_array_equal(workspace[-64:], 165)
                            if not replay:
                                values[0][...] *= .5
                                mask[2] = False
                        if mode == 'loop':
                            dy = np.ones(full.output_shape, 'f4')
                            backward = plan_attention_backward(full, compiler=compiler)
                            back = backward.build(compiler, pool=pool).prepare(*values, *outputs, dy,
                                mask=mask, execution='loop', dispatch='native', buffer_checks='native')
                            for actual, expected in zip(back(), backward_reference(*values, dy, .125, mask)):
                                np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)
                        print('ATTENTION_GEOMETRY_PASS', dtype, backend, mode, width, flush=True)

    def test_whole_program_geometry_selection_and_cache(self):
        compiler = Compiler()
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'program-tuning'
        root.mkdir(parents=True, exist_ok=True)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            width = pool.target.sme_bits // 8
            shapes = ((33, 17), (2*width+1, 17), (2*width+1, 13))
            for dtype in ('f32', 'f16'):
                for backend in ('llvm', 'c'):
                    values = tuple(x[..., ::-1] for x in arrays(shapes, 'f4' if dtype == 'f32' else 'f2'))
                    mask = np.ones((33, 2*width+1), bool)[:, ::-1]
                    mask[0] = False
                    base = plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2,
                        dtype=dtype, backend=backend, parallelism='regions', tile=(16, width),
                        scale=.125, masked=True, causal=True)
                    outputs = (np.full(base.output_shape, 1234, 'f4'), np.full(base.lse_shape, 1234, 'f4'))
                    name = backend+'-'+dtype
                    options = dict(compiler=compiler, pool=pool, mask=mask, outputs=outputs,
                        reference=reference(*values, .125, mask, True), rtol=1e-3, atol=1e-4,
                        database=ProgramTuningDatabase(root/(name+'.sqlite3')),
                        environment={'memory': 'default-first-touch'}, rounds=4, repetitions=8, warmups=1,
                        policy=ConfirmationPolicy(reference_index=0, rounds=32), max_seconds=600)
                    result = tune_attention(base, *values, **options)
                    originals = _attention_variants(base, 'regions', compiler)
                    self.assertEqual(len(originals), 3)
                    inputs = dict(zip(('q', 'k', 'v'), values), mask=mask)
                    variants = _with_attention_preparations(originals, inputs, outputs)
                    from examples.reference_attention.attention_workers import _region_worker_alternatives
                    variants = _region_worker_alternatives(variants, inputs, outputs, pool)
                    self.assertEqual([r['status'] for r in result.report['candidates']],
                                     ['measured']*min(8,len(variants))+['budget-skipped']*max(0,len(variants)-8))
                    result.save(root/(name+'.json'))
                    for output in outputs: np.testing.assert_array_equal(output, 1234)
                    values[0][...] *= .5
                    mask[1] = False
                    options['reference'] = reference(*values, .125, mask, True)
                    with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('cache retimed')):
                        hit = tune_attention(base, *values, **options)
                    self.assertTrue(hit.reused)
                    for actual, expected in zip(hit.call(), options['reference']):
                        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
                    print('ATTENTION_GEOMETRY_TUNING_PASS', name, result.report['selected'],
                          result.report['confirmation']['summary'], flush=True)


if __name__ == '__main__': unittest.main()
