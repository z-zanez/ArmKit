"""Fused score/online recurrence candidates through the ordinary attention runtime."""

import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from examples.reference_attention import plan_attention, plan_attention_backward
from examples.reference_attention.attention import _fuse_score_regions
import test_attention


class AttentionRegionTests(test_attention.AttentionTests):
    def plan(self, shapes, **options):
        return _fuse_score_regions(super().plan(shapes, **options), self.compiler)

    def test_fusion_storage_counts_and_mixed_tail(self):
        for n in (0, 1, 19, 32, 33, 65, 97, 129):
            shapes = ((33, 13), (n, 13), (n, 17))
            with patch('subprocess.run', side_effect=AssertionError('planner compiled')):
                plain = super().plan(shapes, tile=(16, 64), causal=True)
                fused = _fuse_score_regions(plain, self.compiler)
            expected = n > 0 and 0 < n % 64 <= 32
            self.assertEqual(bool(fused.separated_kernels), expected)
            if expected:
                self.assertEqual(plain.call_count-fused.call_count, 3)
                self.assertIs(_fuse_score_regions(fused, self.compiler), fused)
                names = {name for name, *_ in fused.buffer_specs}
                self.assertEqual('scores' in names, n > 64)
            backward = plan_attention_backward(fused, compiler=self.compiler)
            self.assertEqual({s.kernel.digest for s in backward.kernels if s.key[0] == 'score'},
                             {s.kernel.digest for s in plain.kernels if s.key[0] == 'score'})

    def test_mixed_fused_tail_executes_all_modes(self):
        shapes = ((17, 13), (65, 13), (65, 7))
        mask = np.ones((17, 65), bool)
        mask[0] = False
        mask[1, :64] = False
        for backend in ('llvm', 'c'):
            for execution in ('graph', 'loop'):
                self.run_case(shapes, backend=backend, tile=(16, 64), mask=mask, execution=execution)

    def test_failed_inspection_preserves_separate_stages(self):
        plain = super().plan(((7, 5), (11, 5), (11, 3)), tile=(4, 4))
        with patch.object(self.compiler, 'inspect', side_effect=NotImplementedError('unsupported')):
            self.assertIs(_fuse_score_regions(plain, self.compiler), plain)

    def test_mixed_precision_value_and_backward_contracts(self):
        from aks import Schedule
        for dtype in ('f16', 'bf16'):
            options = dict(dtype=dtype)
            if dtype == 'bf16':
                options['matrix_schedule'] = Schedule(matrix_engine='sme', bf16_mode='sme-standard',
                                                      output_layout='strided')
            for tile_n in (32, 64):
                base = super().plan(((17, 7), (65, 7), (65, 5)), tile=(16, tile_n), **options)
                fused = _fuse_score_regions(base, self.compiler)
                self.assertTrue(fused.separated_kernels)
                self.assertTrue(any(s.key[0] == 'value' for s in fused.kernels))
                self.assertEqual('scores' in dict((s[0], s[1]) for s in fused.buffer_specs), tile_n == 64)
                backward = plan_attention_backward(fused, compiler=self.compiler)
                self.assertEqual({s.kernel.digest for s in backward.kernels if s.key[0] == 'score'},
                                 {s.kernel.digest for s in base.kernels if s.key[0] == 'score'})


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME allocation')
class NativeAttentionRegionTests(unittest.TestCase):
    def test_recurrence_runtime_and_backward(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from test_attention_backward import reference as backward_reference
        compiler = Compiler()
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                cases = ((17, 19, 13, 16, True), (17, 81, 13, 16, False),
                         (17, 65, 13, 64, False), (17, 19, 0, 16, True))
                for m, n, d, tile_n, causal in cases:
                    shapes = ((1, m, d), (2, n, d), (n, 7))
                    values = tuple(a[..., ::-1, ::-1] for a in test_attention.arrays(shapes))
                    mask = np.ones((m, n), bool)[:, ::-1]
                    mask[0] = False
                    mask[1, :n-1] = False
                    for parallelism, execution in (('tiles', 'graph'), ('tiles', 'loop'), ('regions', 'regions')):
                        base = plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2,
                            backend=backend, tile=(16, tile_n), masked=True, causal=causal,
                            parallelism=parallelism, scale=.25)
                        plan = _fuse_score_regions(base, compiler)
                        self.assertTrue(plan.separated_kernels)
                        outputs = (np.empty(plan.output_shape, 'f4')[..., ::-1],
                                   np.empty(plan.lse_shape, 'f4')[..., ::-1])
                        work = np.full(plan.workspace_bytes+128, 165, 'u1')
                        program = plan.build(compiler, pool=pool).prepare(*values, mask=mask,
                            outputs=outputs, workspace=work[64:-64], execution=execution,
                            buffer_checks='native', dispatch='native')
                        for replay in range(2):
                            with np.errstate(all='ignore'): actual = program()
                            for a, b in zip(actual, test_attention.reference(*values, .25, mask, causal)):
                                np.testing.assert_allclose(a, b, rtol=8e-4, atol=8e-5, equal_nan=True)
                            values[0][...] *= .5
                            np.testing.assert_array_equal(work[:64], 165)
                            np.testing.assert_array_equal(work[-64:], 165)
                        if execution == 'loop' and d:
                            program()
                            dy = np.ones(plan.output_shape, 'f4')
                            backward = plan_attention_backward(plan, compiler=compiler)
                            back = backward.build(compiler, pool=pool).prepare(*values, *outputs, dy, mask=mask, execution='loop')
                            with np.errstate(all='ignore'):
                                expected = backward_reference(*values, dy, .25, mask, causal)
                                result = back()
                            for a, b in zip(result, expected):
                                np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-4, equal_nan=True)
                        if d:
                            saved = values[0].copy()
                            values[0][..., 2, 0] = np.nan
                            with np.errstate(all='ignore'): actual = program()
                            self.assertTrue(np.isnan(actual[0][..., 2, :]).all())
                            self.assertTrue(np.isnan(actual[1][..., 2]).all())
                            values[0][...] = saved
                        print('ATTENTION_REGION_PASS', backend, list((m, n, d, tile_n)), execution, flush=True)

    def test_paired_complete_forward_timing(self):
        from aks import CpuTopology
        from aks.native_timing import NativeTimer
        from aks.pool import NativePool
        from aks.runtime import Compiler, file_hash
        compiler = Compiler()
        timer, reports = NativeTimer(compiler), []
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])
        root.mkdir(parents=True, exist_ok=True)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                for m, n, d, tile_n in ((32, 32, 32, 32), (64, 256, 64, 32), (64, 257, 64, 64)):
                    shapes = ((m, d), (n, d), (n, d))
                    values = test_attention.arrays(shapes)
                    for parallelism, execution in (('tiles', 'loop'), ('regions', 'regions')):
                        plain = plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2,
                            backend=backend, tile=(32, tile_n), causal=True, parallelism=parallelism)
                        fused = _fuse_score_regions(plain, compiler)
                        self.assertTrue(fused.separated_kernels)
                        executables = [p.build(compiler, pool=pool) for p in (plain, fused)]
                        calls = [e.prepare(*values, execution=execution) for e in executables]
                        expected = test_attention.reference(*values, plain.scale, causal=True)
                        for call in calls:
                            for a, b in zip(call(), expected):
                                np.testing.assert_allclose(a, b, rtol=8e-4, atol=8e-5)
                        timings = [[], []]
                        for round_index in range(8):
                            for index in ((0, 1) if round_index % 2 == 0 else (1, 0)):
                                timings[index].append(timer.measure(calls[index], 16))
                        values[0][...] *= .5
                        for call in calls:
                            for a, b in zip(call(), test_attention.reference(*values, plain.scale, causal=True)):
                                np.testing.assert_allclose(a, b, rtol=8e-4, atol=8e-5)
                        reports.append(dict(backend=backend, shape=[m, n, d], tile_n=tile_n, execution=execution,
                            timings_ns=timings, median_ns=[float(np.median(t)) for t in timings],
                            p95_round_mean_ns=[float(np.percentile(t, 95)) for t in timings],
                            workspace_bytes=[p.workspace_bytes for p in (plain, fused)],
                            calls=[p.call_count for p in (plain, fused)]))
                        print('ATTENTION_REGION_TIMING', json.dumps(reports[-1]), flush=True)
        binaries = {str(p): file_hash(p) for p in compiler.cache.rglob('*.so')}
        (root/'attention-region-timing.json').write_text(json.dumps(dict(
            status='passed', reports=reports, timer=timer.evidence, binaries=binaries,
            timing_scope='complete native forward; includes packing and dispatch; excludes Python, allocation and compilation',
            rounds=8, repetitions=16, hpckit_qualification=False), indent=2), encoding='utf-8')


if __name__ == '__main__': unittest.main()
