"""Scheduled tests of automatic packing, not portable timing simulations."""

import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import ConfirmationPolicy, CpuTopology, ProgramTuningDatabase, Schedule, bfloat16_dtype
from examples.reference_attention import plan_attention, plan_attention_backward, tune_attention, tune_attention_backward
from examples.reference_attention.attention_backward import _fuse_backward_scores
from examples.reference_attention.attention_backward_tuning import _BackwardVariant
from examples.reference_attention.attention_preparation import _with_attention_preparations
from examples.reference_attention.attention_workers import _region_worker_alternatives
from examples.reference_attention.attention_tuning import _AttentionVariant, _attention_variants
from aks.pool import NativePool
from aks.program_preparation import _PackingVariant
from aks.runtime import Compiler
from test_attention import arrays, reference
from test_attention_backward import reference as backward_reference


def make_plans(compiler, pool, dtype, backend):
    shapes = ((1, 65, 7), (2, 97, 7), (97, 5))
    options = {}
    if dtype == 'bf16':
        options['matrix_schedule'] = Schedule(matrix_engine='sme', output_layout='strided',
                                              bf16_mode='sme-standard')
    forward = plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2,
        dtype=dtype, backend=backend, tile=(16, 16), parallelism='regions',
        masked=True, causal=True, scale=.125, **options)
    return forward, plan_attention_backward(forward, compiler=compiler)


def output_views(shapes):
    backing = tuple(np.full((*s[:-1], 2*s[-1]), 1234, 'f4') for s in shapes)
    return backing, tuple(a[..., ::2][..., ::-1] for a in backing)


def variants_for(plan, mode, inputs, outputs, compiler, backward):
    if backward:
        fused = _fuse_backward_scores(plan, compiler)
        originals = (_BackwardVariant(plan, mode),)
        if fused is not plan: originals += (_BackwardVariant(fused, mode),)
    else:
        originals = _attention_variants(plan, mode, compiler)
    return originals, _with_attention_preparations(originals, inputs, outputs)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeProgramPreparationTests(unittest.TestCase):
    def cases(self, compiler, pool):
        for dtype in ('f32', 'f16', 'bf16'):
            storage = bfloat16_dtype() if dtype == 'bf16' else ('f4' if dtype == 'f32' else 'f2')
            for backend in ('llvm', 'c'):
                forward, backward = make_plans(compiler, pool, dtype, backend)
                shapes = (forward.query_shape, forward.key_shape, forward.value_shape)
                for mode in ('loop', 'regions'):
                    values = tuple(a[..., ::-1, ::-1] for a in arrays(shapes, storage))
                    mask = np.ones((65, 97), bool)[:, ::-1]
                    mask[0] = False
                    mask[1, :32] = False
                    saved = forward.build(compiler, pool=pool).prepare(*values, mask=mask,
                        execution=mode, dispatch='native', buffer_checks='native')
                    gradient = np.ones(forward.output_shape, 'f4')[..., ::-1]
                    yield dtype, backend, mode, forward, backward, values, mask, saved, gradient

    def check_outputs(self, actual, expected, backing):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            np.testing.assert_allclose(a, b, rtol=2e-3, atol=2e-4)
        for a in backing: np.testing.assert_array_equal(a[..., 1::2], 1234)

    def test_every_packing_variant_replay_and_guards(self):
        compiler = Compiler()
        records = []
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'packing-direct'
        root.mkdir(parents=True, exist_ok=False)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for dtype, backend, mode, forward, backward, values, mask, saved, gradient in self.cases(compiler, pool):
                for is_backward, plan in ((False, forward), (True, backward)):
                    inputs = dict(zip(('q', 'k', 'v'), values), mask=mask)
                    if is_backward:
                        saved()
                        inputs.update(output=saved.outputs[0], logsumexp=saved.outputs[1], gradient=gradient)
                    shapes = ((forward.query_shape, forward.key_shape, forward.value_shape) if is_backward
                              else (forward.output_shape, forward.lse_shape))
                    backing, outputs = output_views(shapes)
                    originals, variants = variants_for(plan, mode, inputs, outputs, compiler, is_backward)
                    packed = variants[len(originals):]
                    self.assertEqual(len(packed), len(originals))
                    for index, variant in enumerate(packed):
                        with self.subTest(dtype=dtype, backend=backend, mode=mode, backward=is_backward, variant=index):
                            storage = np.full(variant.workspace_bytes+128, 165, 'u1')
                            call = variant.prepare(compiler, pool, inputs, outputs, storage[64:-64])
                            self.assertEqual(call.graph.preparation_workspace.nbytes,
                                             variant.preparation.workspace_bytes)
                            mask[:] = True
                            mask[0] = False
                            for replay in range(3):
                                if replay:
                                    values[0][...] *= .5
                                    values[1][...] += .0625
                                    values[2][...] *= -.75
                                    gradient[...] *= -.5
                                    mask[1] = False
                                if replay == 2: mask[:] = False
                                if is_backward: saved()
                                # Original scratch includes constants: poison only added packing storage.
                                storage[64+variant.packing_offset:-64] = 0xFF
                                for a in outputs: a.fill(1234)
                                snapshots = {name: a.copy() for name, a in inputs.items()}
                                expected = (backward_reference(*values, gradient, .125, mask, True) if is_backward
                                            else reference(*values, .125, mask, True))
                                self.check_outputs(call(), expected, backing)
                                for name, a in inputs.items(): np.testing.assert_array_equal(a, snapshots[name])
                                np.testing.assert_array_equal(storage[:64], 165)
                                np.testing.assert_array_equal(storage[-64:], 165)
                            records.append(dict(dtype=dtype, backend=backend, execution=mode,
                                backward=is_backward, variant=index, definition=variant.to_dict(), replays=3))
                    print('PACKING_DIRECT_PASS', dtype, backend, mode, is_backward, len(packed), flush=True)
        with (root/'cases.json').open('x', encoding='utf-8') as stream:
            json.dump(dict(status='passed', cases=records, release_accepted=False), stream, indent=2)

    def test_complete_program_search_and_winner_only_restore(self):
        compiler = Compiler()
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'packing-tuning'
        root.mkdir(parents=True, exist_ok=False)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for dtype, backend, mode, forward, backward, values, mask, saved, gradient in self.cases(compiler, pool):
                for is_backward, plan in ((False, forward), (True, backward)):
                    name = '-'.join((dtype, backend, mode, 'backward' if is_backward else 'forward'))
                    inputs = dict(zip(('q', 'k', 'v'), values), mask=mask)
                    if is_backward:
                        saved()
                        inputs.update(output=saved.outputs[0], logsumexp=saved.outputs[1], gradient=gradient)
                    shapes = ((forward.query_shape, forward.key_shape, forward.value_shape) if is_backward
                              else (forward.output_shape, forward.lse_shape))
                    backing, outputs = output_views(shapes)
                    originals, variants = variants_for(plan, mode, inputs, outputs, compiler, is_backward)
                    self.assertEqual(len(variants), 2*len(originals))
                    variants = _region_worker_alternatives(variants, inputs, outputs, pool)
                    options = dict(compiler=compiler, pool=pool, mask=mask, outputs=outputs, execution=mode,
                        rtol=2e-3, atol=2e-4, environment={'memory': 'default-first-touch'},
                        database=ProgramTuningDatabase(root/(name+'.sqlite3')),
                        rounds=4, repetitions=8, warmups=1, max_seconds=1200,
                        policy=ConfirmationPolicy(reference_index=0, rounds=32))

                    def expected():
                        return (backward_reference(*values, gradient, .125, mask, True) if is_backward
                                else reference(*values, .125, mask, True))

                    def search():
                        if is_backward:
                            return tune_attention_backward(plan, *values, *saved.outputs, gradient,
                                                           reference=expected(), **options)
                        return tune_attention(plan, *values, reference=expected(), **options)

                    result = search()
                    self.assertFalse(result.reused)
                    self.assertEqual([r['status'] for r in result.report['candidates']], ['measured']*len(variants))
                    definitions = [dict(definition=v.to_dict(), workspace_bytes=v.workspace_bytes) for v in variants]
                    self.assertEqual(result.report['request']['variants'], json.loads(json.dumps(definitions)))
                    result.save(root/(name+'.json'))
                    for a in outputs: np.testing.assert_array_equal(a, 1234)
                    values[0][...] *= .5
                    values[1][...] += .0625
                    gradient[...] *= -.75
                    mask[1] = False
                    if is_backward: saved()
                    variant_type = _BackwardVariant if is_backward else _AttentionVariant
                    with patch('aks.native_timing.NativeTimer', side_effect=AssertionError('cache retimed')), \
                            patch.object(variant_type, 'prepare', autospec=True, side_effect=variant_type.prepare) as prepare:
                        hit = search()
                    self.assertTrue(hit.reused)
                    self.assertEqual(prepare.call_count, 1)
                    self.assertEqual(hit.cache_key, result.cache_key)
                    self.assertEqual(hit.report, result.report)
                    self.assertEqual(isinstance(hit.configuration, _PackingVariant),
                                     isinstance(variants[result.report['selected']], _PackingVariant))
                    for a in outputs: np.testing.assert_array_equal(a, 1234)
                    self.check_outputs(hit.call(), expected(), backing)
                    print('PACKING_TUNING_PASS', name, result.report['selected'],
                          result.report['confirmation']['summary'], flush=True)


if __name__ == '__main__': unittest.main()
