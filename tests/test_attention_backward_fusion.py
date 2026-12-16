"""Score reconstruction fusion across all existing backward modes."""

from unittest.mock import patch
import unittest

from examples.reference_attention import plan_attention_backward
from examples.reference_attention.attention_backward import _fuse_backward_scores
import test_attention_backward


class BackwardFusionTests(test_attention_backward.AttentionBackwardTests):
    def plans(self, shapes, **options):
        forward, backward = super().plans(shapes, **options)
        return forward, _fuse_backward_scores(backward, self.compiler)

    def test_storage_counts_original_score_contract_and_partial_fallback(self):
        for dtype in ('f32', 'f16'):
            forward, _ = super().plans(((17, 7), (129, 7), (129, 5)), tile=(16, 64), dtype=dtype)
            base = plan_attention_backward(forward, compiler=self.compiler)
            fused = _fuse_backward_scores(base, self.compiler)
            self.assertEqual(fused.separated_kernels, base.kernels)
            self.assertNotIn('scores', [s[0] for s in fused.buffer_specs])
            self.assertEqual(base.call_count-fused.call_count, 6)
            scores = {s.key[1:]: s for s in base.kernels if s.key[0] == 'score'}
            for spec in fused.kernels:
                if spec.key[0] == 'score_probability':
                    self.assertEqual(spec.schedule, scores[spec.key[1:]].schedule)
            inspect = self.compiler.inspect
            def fail_wide(kernel, **kwargs):
                if any(n.op == 'matmul' and n.shape[-1] > 32 for n in kernel.nodes):
                    raise NotImplementedError('unsupported wide case')
                return inspect(kernel, **kwargs)
            with patch.object(self.compiler, 'inspect', side_effect=fail_wide):
                partial = _fuse_backward_scores(base, self.compiler)
            self.assertIn('scores', [s[0] for s in partial.buffer_specs])
            self.assertEqual(base.call_count-partial.call_count, 2)
            with patch.object(self.compiler, 'inspect', side_effect=NotImplementedError('unsupported')):
                self.assertIs(_fuse_backward_scores(base, self.compiler), base)


if __name__ == '__main__': unittest.main()
