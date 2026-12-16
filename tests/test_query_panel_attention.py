"""Query-panel Attention handles changing inputs, causal masks and both tails."""
import os
from pathlib import Path
import unittest
import numpy as np

from aks import CpuTopology, jit
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty
from examples.source_query_panel_attention import attention


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution')
class QueryPanelAttentionTests(unittest.TestCase):
    def test_masked_lanes_at_lowest_finite_score(self):
        from examples.source_block_attention import attention as flat
        backend = os.environ.get('AKS_TEST_BACKEND', 'llvm')
        q = np.ones((1, 3, 1), dtype='f4')
        k = np.full((1, 3, 1), np.finfo('f4').min, dtype='f4')
        v = np.array([2, 4, 12], dtype='f4').reshape(1, 3, 1)
        for source in (flat, attention):
            with jit(source, backend=backend) as fn:
                for causal in (False, True):
                    options = dict(query_rows=4, key_rows=2, causal=causal, probability_dtype='f32')
                    if source is attention:
                        options['inner_rows'] = 2
                    out = np.full_like(q, np.nan)
                    fn[(1, 1)](q, k, v, out, **options)
                    expected = [2, 3, 6] if causal else [6, 6, 6]
                    np.testing.assert_allclose(out.ravel(), expected, rtol=1e-6)

    def test_causal_and_noncausal_tails_with_fresh_inputs(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'query-panel-cache')
        rng = np.random.default_rng(110232)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='single-numa'), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                for causal in (False, True):
                    with self.subTest(backend=backend, causal=causal):
                        q, k, v = [guarded_copy(rng.normal(0, .3, (2, rows, 64)).astype('f4'))
                                   for rows in (65, 97, 97)]
                        output = guarded_empty((2, 65, 64), 'f4')
                        options = dict(query_rows=64, key_rows=32, causal=causal)
                        with jit(attention, compiler=compiler, pool=pool, backend=backend) as fn:
                            compiled = fn[(2, 2)].compile(q.array, k.array, v.array, output.array, **options)
                            workspace = guarded_empty(compiled.workspace_bytes, 'u1')
                            with compiled.prepare(q.array, k.array, v.array, output.array,
                                                  workspace=workspace.array, **options) as call:
                                for replay in range(2):
                                    output.array.fill(np.nan)
                                    call()
                                    scores = q.array.astype('f8') @ k.array.astype('f8').transpose(0, 2, 1) / 8
                                    if causal:
                                        scores = np.where(np.arange(97)[None, :] <= np.arange(65)[:, None], scores, -np.inf)
                                    probability = np.exp(scores - scores.max(-1, keepdims=True))
                                    expected = probability / probability.sum(-1, keepdims=True) @ v.array.astype('f8')
                                    np.testing.assert_allclose(output.array, expected, rtol=3e-5, atol=3e-6)
                                    q.array[...] *= -.5
                                    v.array[...] *= -.25
                                    for guard in (q, k, v, output, workspace):
                                        guard.check()


    def test_rectangular_values_and_empty_key_domain(self):
        from examples.source_block_attention import attention as flat_source
        rng = np.random.default_rng(107)
        backend = os.environ.get('AKS_TEST_BACKEND', 'llvm')
        for source in (attention, flat_source):
            for keys in (0, 19):
                q = rng.uniform(-.3, .3, (1, 13, 8)).astype('f4')
                k = rng.uniform(-.3, .3, (1, keys, 8)).astype('f4')
                v = rng.uniform(-.3, .3, (1, keys, 5)).astype('f4')
                out = np.full((1, 13, 5), np.nan, dtype='f4')
                options = dict(query_rows=16, key_rows=16, probability_dtype='f32')
                if source is attention:
                    options['inner_rows'] = 8
                with self.subTest(source=source.__module__, keys=keys), jit(source, backend=backend) as fn:
                    fn[(1, 1)](q, k, v, out, **options)
                    expected = np.zeros_like(out)
                    if keys:
                        scores = q.astype('f8') @ k.astype('f8').transpose(0, 2, 1) / np.sqrt(8)
                        probs = np.exp(scores - scores.max(-1, keepdims=True))
                        expected = (probs / probs.sum(-1, keepdims=True)) @ v
                    np.testing.assert_allclose(out, expected, rtol=3e-5, atol=3e-6)


if __name__ == '__main__':
    unittest.main()
