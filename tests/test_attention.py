"""Online attention: independent dense reference and generated graph contracts."""

from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Schedule, bfloat16_dtype
from examples.reference_attention import plan_attention
from test_auto_schedule import TARGET
from test_loop import install_reference_loop
import test_group


def reference(q, k, v, scale, mask=None, causal=False):
    batch = np.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])
    m, n, dv = q.shape[-2], k.shape[-2], v.shape[-1]
    if n == 0:
        return np.zeros((*batch, m, dv)), np.full((*batch, m), -np.inf)
    scores = np.matmul(q.astype('f8'), k.astype('f8').swapaxes(-1, -2)) * scale
    scores = np.broadcast_to(scores, (*batch, m, n))
    active = np.ones(scores.shape, bool) if mask is None else np.broadcast_to(mask, scores.shape)
    if causal: active = active & (np.arange(m)[:, None] >= np.arange(n)[None, :])
    scores = np.where(active, scores, -np.inf)
    maximum = scores.max(-1, keepdims=True)
    with np.errstate(all='ignore'):
        exponential = np.exp(scores - np.where(np.isneginf(maximum), 0, maximum))
        denominator = exponential.sum(-1, keepdims=True)
        probabilities = exponential / np.where(denominator > 0, denominator, 1)
        return probabilities @ v.astype('f8'), (maximum + np.log(denominator))[..., 0]


def arrays(shapes, dtype='f4', seed=1947):
    rng = np.random.default_rng(seed)
    return tuple(rng.normal(size=s).astype(dtype) for s in shapes)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        fixture = test_group.GroupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.compiler, self.pool = fixture, fixture.compiler, fixture.pool
        self.loop_state = install_reference_loop(self.pool)

    def plan(self, shapes, **options):
        return plan_attention(*shapes, compiler=self.compiler, target=TARGET, workers=2, **options)

    def run_case(self, shapes, *, backend='llvm', tile=(3, 4), mask=None, causal=False, dtype='f32', scale=None, execution='graph'):
        plan = self.plan(shapes, backend=backend, tile=tile, masked=mask is not None,
                         causal=causal, dtype=dtype, scale=scale)
        values = arrays(shapes, plan.dtype.numpy_name)
        executable = plan.build(self.compiler, pool=self.pool)
        prepared = executable.prepare(*values, mask=mask, execution=execution)
        before = len(self.fixture.fixture.dispatches)
        for iteration in range(2):
            if iteration:
                values[0][...] *= 0.5
                values[2][...] *= -0.25
            with np.errstate(all='ignore'), patch.object(self.pool, 'prepare_graph', side_effect=AssertionError('replanned')):
                result = prepared()
            for actual, expected in zip(result, reference(*values, plan.scale, mask, causal)):
                np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-5)
        self.assertFalse(self.fixture.errors)
        self.assertEqual(len(self.fixture.fixture.dispatches)-before, 2 if execution == 'graph' else 0)
        if execution == 'graph':
            self.assertEqual(len(prepared.graph.original_calls), plan.call_count)
        else:
            self.assertEqual(prepared.graph.call_count, plan.call_count)
        return plan, executable, prepared

    def test_compact_recurrence_all_parities_masks_and_empty(self):
        for columns in (0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 28):
            for backend in ('llvm', 'c'):
                with self.subTest(columns=columns, backend=backend):
                    shapes = ((1, 7, 5), (2, columns, 5), (columns, 6))
                    mask = np.ones((7, columns), bool)
                    mask[0] = False
                    mask[1, :8] = False
                    self.run_case(shapes, mask=mask, backend=backend, execution='loop', dtype='f16')
        for shapes in (((0, 4), (7, 4), (7, 5)), ((0, 3, 4), (1, 7, 4), (7, 5)),
                       ((3, 0), (7, 0), (7, 5)), ((3, 4), (7, 4), (7, 0))):
            self.run_case(shapes, scale=0.5, execution='loop')

    def test_compact_causal_strides_bfloat_and_bounded_metadata(self):
        counts = []
        bfloat16_dtype()
        for columns in (28, 84):
            shapes = ((1, 7, 5), (2, columns, 5), (columns, 6))
            schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard', output_layout='strided')
            plan = self.plan(shapes, dtype='bf16', matrix_schedule=schedule, tile=(3, 4), causal=True)
            values = tuple(a[..., ::-1, ::-1] for a in arrays(shapes, 'bfloat16'))
            executable = plan.build(self.compiler, pool=self.pool)
            outputs = (np.empty(plan.output_shape, 'f4')[..., ::-1], np.empty(plan.lse_shape, 'f4')[..., ::-1])
            with patch.object(type(plan), 'tiles', side_effect=AssertionError('expanded tiles')):
                prepared = executable.prepare(*values, outputs=outputs, execution='loop')
            counts.append((prepared.graph.descriptor_count, prepared.graph.template_task_count))
            for _ in range(2):
                with np.errstate(all='ignore'): actual = prepared()
                for a, b in zip(actual, reference(*values, plan.scale, causal=True)):
                    np.testing.assert_allclose(a, b, rtol=3e-4, atol=3e-5)
            with self.assertRaisesRegex(ValueError, 'policy'):
                executable.prepare(*values, execution='loop', policy='ready')
        self.assertEqual(counts[0], counts[1])

    def test_coarse_regions_broadcast_masks_tails_and_replay(self):
        for shapes in (((1, 7, 5), (2, 11, 5), (11, 6)), ((2, 3, 7, 5), (2, 1, 11, 5), (1, 3, 11, 6)),
                       ((3, 4), (0, 4), (0, 5)), ((0, 4), (7, 4), (7, 5)), ((3, 4), (7, 4), (7, 0))):
            for backend in ('llvm', 'c'):
                with self.subTest(shapes=shapes, backend=backend):
                    plan = self.plan(shapes, backend=backend, tile=(3, 4), parallelism='regions', masked=True, causal=True)
                    values = tuple(a[..., ::-1, ::-1] for a in arrays(shapes))
                    mask = np.ones((shapes[0][-2], shapes[1][-2]), bool)[:, ::-1]
                    executable = plan.build(self.compiler, pool=self.pool)
                    prepared = executable.prepare(*values, mask=mask)
                    self.assertEqual(prepared.graph.task_count, plan.region_count)
                    self.assertTrue(all(spec.schedule.threads == 1 for spec in plan.kernels))
                    self.assertEqual(plan.workspace_bytes, plan.member_workspace_bytes*plan.region_count)
                    for _ in range(2):
                        with np.errstate(all='ignore'): actual = prepared()
                        for a, b in zip(actual, reference(*values, plan.scale, mask, True)):
                            np.testing.assert_allclose(a, b, rtol=3e-4, atol=3e-5)
                        mask[...] = False
                    with self.assertRaisesRegex(ValueError, 'workspace'):
                        executable.prepare(*values, mask=mask, workspace=np.empty(plan.workspace_bytes-1, 'u1'))

    def test_tails_rectangular_batch_broadcast_and_both_emitters(self):
        shapes = ((2, 3, 7, 5), (2, 1, 11, 5), (1, 3, 11, 6))
        for backend in ('llvm', 'c'):
            with self.subTest(backend=backend): self.run_case(shapes, backend=backend)

    def test_boolean_and_causal_masks_empty_rows_and_late_support(self):
        shapes = ((7, 5), (11, 5), (11, 6))
        mask = np.ones((7, 11), bool)
        mask[0, :] = False
        mask[1, :8] = False
        mask[2, 4:] = False
        for causal in (False, True):
            self.run_case(shapes, mask=mask, causal=causal)
        self.run_case(((2, 7, 5), (1, 11, 5), (11, 6)), mask=mask[None, :, :])

    def test_one_tile_many_tiles_and_explicit_zero_scale(self):
        shapes = ((5, 3), (9, 3), (9, 2))
        for tile in ((1, 1), (16, 16), (4, 9)):
            self.run_case(shapes, tile=tile)
        self.run_case(shapes, tile=(2, 3), scale=0)

    def test_empty_keys_queries_batches_head_and_value_dimensions(self):
        for shapes in (((3, 4), (0, 4), (0, 5)), ((0, 4), (7, 4), (7, 5)),
                       ((0, 3, 4), (1, 7, 4), (7, 5)), ((3, 0), (7, 0), (7, 5)),
                       ((3, 4), (7, 4), (7, 0))):
            with self.subTest(shapes=shapes): self.run_case(shapes, scale=0.5)

    def test_fp16_value_conversion_and_explicit_bfloat_contract(self):
        shapes = ((5, 3), (9, 3), (9, 2))
        self.run_case(shapes, dtype='f16')
        bfloat16_dtype()
        with self.assertRaisesRegex((ValueError, NotImplementedError), 'BF16|bf16'):
            self.plan(shapes, dtype='bf16')
        schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard', output_layout='strided')
        for backend in ('llvm', 'c'):
            plan = self.plan(shapes, dtype='bf16', matrix_schedule=schedule, backend=backend, tile=(3, 4))
            values = arrays(shapes, 'bfloat16')
            with np.errstate(all='ignore'):
                actual = plan.build(self.compiler, pool=self.pool).prepare(*values)()
            for result, expected in zip(actual, reference(*values, plan.scale)):
                np.testing.assert_allclose(result, expected, rtol=3e-4, atol=3e-5)
            self.assertTrue(all(s.schedule.bf16_mode == 'strict' for s in plan.kernels if s.key[0] == 'accumulate'))

    def test_bounded_workspace_and_deduplicated_templates(self):
        small = self.plan(((64, 32), (128, 32), (128, 16)), tile=(32, 32))
        large = self.plan(((4, 512, 32), (1, 1024, 32), (1024, 16)), tile=(32, 32))
        self.assertEqual(small.workspace_bytes, large.workspace_bytes)
        self.assertEqual(len(small.kernels), len(large.kernels))
        self.assertLess(large.workspace_bytes, 4*512*1024*4)
        with self.assertRaisesRegex(ValueError, 'workspace'):
            small.build(self.compiler, pool=self.pool, workspace_limit=small.workspace_bytes-1)
        self.assertFalse(self.fixture.compiled)
        exe = small.build(self.compiler, pool=self.pool)
        self.assertEqual(len(exe.children), len(small.kernels))

    def test_negative_strides_padded_outputs_and_parent_guards(self):
        shapes = ((5, 3), (9, 3), (9, 2))
        plan = self.plan(shapes, tile=(3, 4), masked=True, causal=True)
        exe = plan.build(self.compiler, pool=self.pool)
        values = tuple(a[::-1, ::-1] for a in arrays(shapes))
        mask = np.ones((5, 9), bool)[:, ::-1]
        guards = (np.full((5, 4), -73, 'f4'), np.full((10,), -73, 'f4'))
        outputs = (guards[0][:, ::-2], guards[1][::-2])
        workspace = np.empty((exe.workspace_bytes+7)//8, 'u8').view('u1')
        prepared = exe.prepare(*values, mask=mask, outputs=outputs, workspace=workspace)
        with np.errstate(all='ignore'): prepared()
        for actual, expected in zip(outputs, reference(*values, plan.scale, mask, True)):
            np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-5)
        np.testing.assert_array_equal(guards[0][:, ::2], -73)
        np.testing.assert_array_equal(guards[1][::2], -73)
        workspace.shape = (1, workspace.size)
        with self.assertRaisesRegex(ValueError, 'metadata'): prepared()
        workspace.shape = (-1,)
        mask.shape = (1, 5, 9)
        with self.assertRaisesRegex(ValueError, 'metadata'): prepared()

    def test_changed_mask_and_scratch_poison_do_not_reuse_old_state(self):
        shapes = ((5, 3), (9, 3), (9, 2))
        plan = self.plan(shapes, tile=(3, 4), masked=True)
        exe = plan.build(self.compiler, pool=self.pool)
        values, mask = arrays(shapes), np.ones((5, 9), bool)
        workspace = np.empty((exe.workspace_bytes+7)//8, 'u8').view('u1')
        prepared = exe.prepare(*values, mask=mask, workspace=workspace)
        with np.errstate(all='ignore'): prepared()
        mask[...] = False
        for spec, offset in zip(plan.buffer_specs, plan.buffer_layout[0]):
            name, shape, dtype = spec
            if name != 'neg_inf': np.ndarray(shape, dtype, buffer=workspace, offset=offset)[...] = np.nan
        with np.errstate(all='ignore'): result = prepared()
        np.testing.assert_array_equal(result[0], 0)
        np.testing.assert_array_equal(result[1], -np.inf)

    def test_plan_and_prepare_reject_invalid_contracts(self):
        shapes = ((5, 3), (9, 3), (9, 2))
        for options in (dict(tile=(0, 4)), dict(dtype='i8'), dict(scale=float('inf')), dict(scale=True),
                        dict(masked=1), dict(causal=1), dict(backend='cuda'),
                        dict(matrix_schedule=Schedule(matrix_engine='sme')),
                        dict(vector_schedule=Schedule(matrix_engine='sve', math_mode='fast'))):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                self.plan(shapes, **options)
        with self.assertRaises(ValueError): self.plan(((5, 3), (9, 4), (9, 2)))
        with self.assertRaises(ValueError): self.plan(((5, 3), (9, 3), (8, 2)))
        with patch('subprocess.run', side_effect=AssertionError('inspection compiled')):
            plan = self.plan(shapes)
        exe = plan.build(self.compiler, pool=self.pool)
        values = arrays(shapes)
        with self.assertRaises(ValueError): exe.prepare(*values, mask=np.ones((5, 9), bool))
        with self.assertRaises(ValueError): exe.prepare(values[0].astype('f8'), *values[1:])
        with self.assertRaises(ValueError): exe.prepare(*values, outputs=(values[0][:, :2], np.empty(5, 'f4')))
        with self.assertRaises(ValueError): exe.prepare(*values, workspace=np.empty(1, 'u1'))

    def test_large_logits_nan_propagation_and_empty_target_legality(self):
        shapes = ((3, 2), (7, 2), (7, 2))
        plan = self.plan(shapes, tile=(2, 3), scale=1)
        q = np.array([[1000, -1000], [0, 0], [-1000, 1000]], 'f4')
        k = np.arange(14, dtype='f4').reshape(7, 2) - 5
        v = np.arange(14, dtype='f4').reshape(7, 2)
        program = plan.build(self.compiler, pool=self.pool).prepare(q, k, v)
        with np.errstate(all='ignore'): actual = program()
        for a, b in zip(actual, reference(q, k, v, 1)):
            np.testing.assert_allclose(a, b, rtol=3e-4, atol=3e-5)
        q[0, 0] = np.nan
        with np.errstate(all='ignore'): actual = program()
        self.assertTrue(np.isnan(actual[0][0]).all())
        self.assertTrue(np.isnan(actual[1][0]))
        target = replace(TARGET, features=('sve',), sme_bits=None)
        with self.assertRaises((ValueError, NotImplementedError)):
            plan_attention((0, 4), (0, 4), (0, 5), compiler=self.compiler, target=target)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME attention validation')
class NativeAttentionTests(unittest.TestCase):
    def test_online_attention_dual_backends_masks_tails_and_replay(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            shapes = ((2, 17, 17), (1, 33, 17), (33, 13))
            mask = np.ones((17, 33), bool)
            mask[0] = False
            mask[1, :32] = False
            for backend in ('llvm', 'c'):
                bfloat16_dtype()
                for dtype, numpy_dtype in (('f32', 'f4'), ('f16', 'f2'), ('bf16', 'bfloat16')):
                    values = arrays(shapes, numpy_dtype)
                    schedule = Schedule(matrix_engine='sme', output_layout='strided', threads=2, task_rows=16,
                                        bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                    plan = plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2,
                                          backend=backend, dtype=dtype, tile=(16, 16), masked=True, causal=True,
                                          matrix_schedule=schedule)
                    exe = plan.build(compiler, pool=pool)
                    for policy in ('auto', 'ready'):
                        program = exe.prepare(*values, mask=mask, policy=policy, buffer_checks='native', dispatch='native')
                        for _ in range(2):
                            with np.errstate(all='ignore'): result = program()
                            for actual, expected in zip(result, reference(*values, plan.scale, mask, True)):
                                np.testing.assert_allclose(actual, expected, rtol=8e-4, atol=8e-5)
                            values[0][...] *= 0.5


if __name__ == '__main__': unittest.main()
