"""Compiler-owned score geometry without overriding expert schedules."""

from dataclasses import replace
import unittest
from unittest.mock import patch

from aks import Schedule
from examples.reference_attention import plan_attention_backward
from examples.reference_attention.attention import _fuse_score_regions
from examples.reference_attention.attention_tuning import _attention_variants
import test_attention


class AttentionGeometryTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_attention.AttentionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.compiler = self.fixture.compiler

    def plan(self, n=65, tile_n=64, **options):
        return self.fixture.plan(((17, 7), (n, 7), (n, 5)), tile=(16, tile_n), **options)

    def test_default_width_candidates_preserve_recurrence_and_other_stages(self):
        for dtype in ('f32', 'f16'):
            for backend in ('llvm', 'c'):
                base = self.plan(dtype=dtype, backend=backend, causal=True)
                with patch('subprocess.run', side_effect=AssertionError('planner compiled')):
                    variants = _attention_variants(base, 'graph', self.compiler)
                self.assertEqual(len(variants), 3)
                partial, full = [v.plan for v in variants[1:]]
                self.assertTrue(any(s.key[0] == 'score' for s in partial.kernels))
                self.assertFalse(any(s.key[0] == 'score' for s in full.kernels))
                self.assertNotIn('scores', [s[0] for s in full.buffer_specs])
                self.assertEqual(full.separated_kernels, base.kernels)
                self.assertEqual(tuple(full.tiles()), tuple(base.tiles()))
                untouched = tuple(s for s in base.kernels if s.key[0] not in ('score', 'normalize'))
                self.assertEqual(tuple(s for s in full.kernels if s.key[0] != 'score_normalize'), untouched)
                for spec in full.kernels:
                    if spec.key[0] != 'score_normalize': continue
                    expected = replace(base._default_score_schedule, tile=(16, 64 if spec.key[2] == 64 else 32, 32))
                    self.assertEqual(spec.schedule, expected)
                backward = plan_attention_backward(full, compiler=self.compiler)
                self.assertEqual({s.kernel.digest for s in backward.kernels if s.key[0] == 'score'},
                                 {s.kernel.digest for s in base.kernels if s.key[0] == 'score'})

    def test_expert_schedule_including_identical_default_remains_fixed(self):
        default = self.plan()._default_score_schedule
        for schedule in (default, replace(default, tile=(16, 64, 32))):
            base = self.plan(matrix_schedule=schedule)
            self.assertIsNone(base._default_score_schedule)
            self.assertIs(_fuse_score_regions(base, self.compiler, widen_default=True), base)
            variants = _attention_variants(base, 'graph', self.compiler)
            self.assertEqual(len(variants), 2)
            self.assertTrue(all(s.schedule == schedule for s in variants[1].plan.kernels
                                if s.key[0] == 'score_normalize'))

    def test_changed_plan_does_not_reinterpret_expert_geometry_as_default(self):
        base = self.plan()
        specs = tuple(replace(s, schedule=replace(s.schedule, tile=(16, 48, 32)))
                      if s.key[0] == 'score' else s for s in base.kernels)
        modified = replace(base, kernels=specs)
        self.assertIs(_fuse_score_regions(modified, self.compiler, widen_default=True), modified)

    def test_bounded_width_empty_and_no_duplicate_candidates(self):
        for n, tile_n, count, width in ((0, 64, 1, None), (19, 64, 2, 32),
                                      (33, 64, 2, 48), (48, 64, 2, 48),
                                      (64, 64, 2, 64), (65, 128, 1, None),
                                      (129, 128, 2, 32)):
            base = self.plan(n, tile_n)
            variants = _attention_variants(base, 'graph', self.compiler)
            self.assertEqual(len(variants), count, (n, tile_n))
            if width is not None:
                self.assertEqual({s.schedule.tile[1] for s in variants[-1].plan.kernels
                                  if s.key[0] == 'score_normalize'}, {width})

    def test_rejected_wide_inspection_preserves_original_and_partial(self):
        base = self.plan()
        inspect = self.compiler.inspect
        def reject(kernel, **kwargs):
            if kwargs['schedule'].tile[1] > 32: raise NotImplementedError('resource limit')
            return inspect(kernel, **kwargs)
        with patch.object(self.compiler, 'inspect', side_effect=reject):
            variants = _attention_variants(base, 'graph', self.compiler)
        self.assertEqual(len(variants), 2)
        self.assertTrue(any(s.key[0] == 'score' for s in variants[-1].plan.kernels))

    def test_bfloat_precision_still_requires_explicit_contract(self):
        with self.assertRaisesRegex(ValueError, 'BF16'):
            self.plan(dtype='bf16')
        base = self.plan(dtype='bf16', matrix_schedule=Schedule(matrix_engine='sme',
                         output_layout='strided', bf16_mode='sme-standard'))
        self.assertEqual(len(_attention_variants(base, 'graph', self.compiler)), 2)

    def test_vector_length_drives_width_not_lx2_constants(self):
        from examples.reference_attention import plan_attention
        from test_auto_schedule import TARGET
        for bits in (128, 256, 512):
            lanes = bits // 32
            target = replace(TARGET, sve_bits=bits, sme_bits=bits)
            base = plan_attention((3, 7), (3*lanes, 7), (3*lanes, 5), target=target,
                                  compiler=self.compiler, tile=(4, 4*lanes))
            variants = _attention_variants(base, 'graph', self.compiler)
            self.assertEqual(len(variants), 2)
            self.assertEqual({s.schedule.tile[:2] for s in variants[1].plan.kernels
                              if s.key[0] == 'score_normalize'}, {(lanes, 3*lanes)})


if __name__ == '__main__': unittest.main()
