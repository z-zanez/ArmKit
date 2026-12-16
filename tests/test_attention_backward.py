"""Dense derivatives and finite differences for tiled attention recomputation."""

import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Schedule, bfloat16_dtype
from examples.reference_attention import plan_attention, plan_attention_backward
from test_auto_schedule import TARGET
from test_attention import arrays, reference as forward_reference
from test_loop import install_reference_loop
import test_group


def _unbroadcast(value, shape):
    while value.ndim > len(shape): value = value.sum(axis=0)
    for axis, extent in enumerate(shape):
        if extent == 1 and value.shape[axis] != 1: value = value.sum(axis=axis, keepdims=True)
    return value.reshape(shape)


def reference(q, k, v, gradient, scale, mask=None, causal=False):
    if not k.shape[-2]: return tuple(np.zeros(a.shape, 'f8') for a in (q, k, v))
    original = q.shape, k.shape, v.shape
    q, k, v, gradient = (a.astype('f8') for a in (q, k, v, gradient))
    batch = np.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])
    m, n = q.shape[-2], k.shape[-2]
    scores = np.broadcast_to((q @ k.swapaxes(-1, -2))*scale, (*batch, m, n))
    active = np.ones(scores.shape, bool) if mask is None else np.broadcast_to(mask, scores.shape)
    if causal: active = active & (np.arange(m)[:, None] >= np.arange(n)[None, :])
    scores = np.where(active, scores, -np.inf)
    maximum = scores.max(-1, keepdims=True)
    with np.errstate(all='ignore'):
        exponent = np.exp(scores - np.where(np.isneginf(maximum), 0, maximum))
        denominator = exponent.sum(-1, keepdims=True)
        probability = exponent / np.where(denominator > 0, denominator, 1)
    dp = gradient @ v.swapaxes(-1, -2)
    ds = probability * (dp - (probability*dp).sum(-1, keepdims=True)) * scale
    derivatives = ds @ k, ds.swapaxes(-1, -2) @ q, probability.swapaxes(-1, -2) @ gradient
    return tuple(_unbroadcast(result, shape) for result, shape in zip(derivatives, original))


class AttentionBackwardTests(unittest.TestCase):
    def setUp(self):
        fixture = test_group.GroupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.compiler, self.pool = fixture, fixture.compiler, fixture.pool
        self.loop_state = install_reference_loop(self.pool)

    def plans(self, shapes, **options):
        options.setdefault('tile', (3, 4))
        forward = plan_attention(*shapes, compiler=self.compiler, target=TARGET, workers=2, **options)
        return forward, plan_attention_backward(forward, compiler=self.compiler)

    def run_case(self, shapes, *, mask=None, causal=False, dtype='f32', backend='llvm', scale=None, execution='graph'):
        options = {}
        if dtype == 'bf16':
            bfloat16_dtype()
            options['matrix_schedule'] = Schedule(matrix_engine='sme', output_layout='strided', bf16_mode='sme-standard')
        forward, backward = self.plans(shapes, dtype=dtype, backend=backend, scale=scale,
                                      masked=mask is not None, causal=causal, **options)
        values = arrays(shapes, forward.dtype.numpy_name)
        dy = np.random.default_rng(2771).normal(size=forward.output_shape).astype('f4')
        fwd = forward.build(self.compiler, pool=self.pool).prepare(*values, mask=mask)
        executable = backward.build(self.compiler, pool=self.pool)
        bwd = executable.prepare(*values, *fwd.outputs, dy, mask=mask, execution=execution)
        before = len(self.fixture.fixture.dispatches)
        for iteration in range(2):
            if iteration:
                values[0][...] = values[0]*0.5
                dy[...] *= -0.75
                for output in bwd.outputs: output[...] = 917
            with np.errstate(all='ignore'), patch.object(self.pool, 'prepare_graph', side_effect=AssertionError('replanned')):
                fwd()
                result = bwd()
            for actual, expected in zip(result, reference(*values, dy, forward.scale, mask, causal)):
                np.testing.assert_allclose(actual, expected, rtol=6e-4, atol=5e-5)
        self.assertEqual(len(self.fixture.fixture.dispatches)-before, 4 if execution == 'graph' else 2)
        if execution == 'graph':
            self.assertEqual(len(bwd.graph.original_calls), backward.call_count)
        else:
            self.assertEqual(bwd.graph.call_count, backward.call_count)
        self.assertFalse(self.fixture.errors)
        return forward, backward, executable, bwd

    def test_compact_loop_derivatives_masks_broadcast_precisions_and_empty(self):
        for backend in ('llvm', 'c'):
            for dtype in ('f32', 'f16', 'bf16'):
                with self.subTest(backend=backend, dtype=dtype):
                    mask = np.ones((7, 11), bool)
                    mask[0] = False
                    self.run_case(((1, 3, 7, 5), (2, 1, 11, 5), (11, 6)),
                        mask=mask, causal=True, scale=-0.25, dtype=dtype,
                        backend=backend, execution='loop')
        for shapes in (((3, 4), (0, 4), (0, 5)), ((0, 4), (7, 4), (7, 5)),
                       ((0, 3, 4), (1, 7, 4), (7, 5)), ((3, 0), (7, 0), (7, 5)),
                       ((3, 4), (7, 4), (7, 0)), ((6, 4), (12, 4), (12, 5))):
            with self.subTest(shapes=shapes):
                self.run_case(shapes, scale=0.5, execution='loop')

    def test_compact_metadata_bounded_and_no_expanded_tile_traversal(self):
        counts = []
        for shapes in (((6, 5), (12, 5), (12, 6)), ((60, 5), (120, 5), (120, 6))):
            forward, backward = self.plans(shapes)
            values = arrays(shapes)
            saved = tuple(a.astype('f4') for a in forward_reference(*values, forward.scale))
            dy = np.ones(forward.output_shape, 'f4')
            executable = backward.build(self.compiler, pool=self.pool)
            with patch.object(type(forward), 'tiles', side_effect=AssertionError('expanded tiles')):
                bwd = executable.prepare(*values, *saved, dy, execution='loop')
            counts.append((bwd.graph.descriptor_count, bwd.graph.template_task_count))
            self.assertEqual(bwd.graph.call_count, backward.call_count)
        self.assertEqual(counts[0], counts[1])

    def test_compact_negative_strides_and_parallel_vectors(self):
        forward, _ = self.plans(((1, 7, 5), (2, 11, 5), (11, 6)), causal=True)
        vector = Schedule(matrix_engine='sve', tile=(1, 32, 1), threads=2, task_rows=2,
                          output_layout='strided', workspace_reuse=True)
        backward = plan_attention_backward(forward, compiler=self.compiler, vector_schedule=vector)
        values = tuple(a[..., ::-1, ::-1] for a in arrays((forward.query_shape, forward.key_shape, forward.value_shape)))
        saved = tuple(a.astype('f4') for a in forward_reference(*values, forward.scale, causal=True))
        dy = np.ones(forward.output_shape, 'f4')[..., ::-1]
        outputs = tuple(np.empty(a.shape, 'f4')[..., ::-1, ::-1] for a in values)
        executable = backward.build(self.compiler, pool=self.pool)
        bwd = executable.prepare(*values, *saved, dy, outputs=outputs, execution='loop')
        for _ in range(2):
            for output in outputs: output[...] = 917
            with np.errstate(all='ignore'): actual = bwd()
            for a, b in zip(actual, reference(*values, dy, forward.scale, causal=True)):
                np.testing.assert_allclose(a, b, rtol=6e-4, atol=5e-5)
        with self.assertRaisesRegex(ValueError, 'policy'):
            executable.prepare(*values, *saved, dy, execution='loop', policy='ready')

    def test_coarse_owner_regions_broadcast_empty_half_and_replay(self):
        shapes_list = (((1, 3, 7, 5), (2, 1, 11, 5), (11, 6)), ((3, 4), (0, 4), (0, 5)),
                       ((0, 4), (7, 4), (7, 5)), ((1, 3, 4), (0, 7, 4), (7, 5)),
                       ((3, 0), (7, 0), (7, 5)), ((3, 4), (7, 4), (7, 0)))
        for shapes in shapes_list:
            for dtype in ('f32', 'f16'):
                with self.subTest(shapes=shapes, dtype=dtype):
                    forward, backward = self.plans(shapes, dtype=dtype, parallelism='regions', scale=0.5,
                                                    masked=True, causal=True)
                    values = tuple(a[..., ::-1, ::-1] for a in arrays(shapes, forward.dtype.numpy_name))
                    dy = np.ones(forward.output_shape, 'f4')
                    mask = np.ones((shapes[0][-2], shapes[1][-2]), bool)
                    fwd = forward.build(self.compiler, pool=self.pool).prepare(*values, mask=mask)
                    executable = backward.build(self.compiler, pool=self.pool)
                    outputs = tuple(np.full(a.shape, 913, 'f4')[..., ::-1, ::-1] for a in values)
                    bwd = executable.prepare(*values, *fwd.outputs, dy, mask=mask, outputs=outputs)
                    self.assertEqual(bwd.graph.task_count, sum(backward.region_counts))
                    for _ in range(2):
                        for a in outputs: a[...] = 913
                        with np.errstate(all='ignore'):
                            fwd()
                            actual = bwd()
                        for a, b in zip(actual, reference(*values, dy, forward.scale, mask, True)):
                            np.testing.assert_allclose(a, b, rtol=6e-4, atol=5e-5)
                        mask[...] = False

    def test_recomputed_derivatives_both_emitters_and_replay_zeroing(self):
        for backend in ('llvm', 'c'):
            with self.subTest(backend=backend):
                self.run_case(((7, 5), (11, 5), (11, 6)), backend=backend)

    def test_broadcast_gradients_reduce_query_key_and_value_to_original_shapes(self):
        for shapes in (((1, 3, 7, 5), (2, 1, 11, 5), (11, 6)),
                       ((7, 5), (2, 11, 5), (1, 11, 6)),
                       ((2, 7, 5), (11, 5), (1, 11, 6))):
            self.run_case(shapes)

    def test_masks_causality_empty_support_and_negative_scale(self):
        shapes = ((7, 5), (11, 5), (11, 6))
        mask = np.ones((7, 11), bool)
        mask[0] = False
        mask[1, :8] = False
        mask[2, 4:] = False
        for causal in (False, True): self.run_case(shapes, mask=mask, causal=causal, scale=-0.25)
        self.run_case(shapes, mask=np.zeros((7, 11), bool), scale=0)

    def test_empty_dimensions_and_zero_head(self):
        for shapes in (((3, 4), (0, 4), (0, 5)), ((0, 4), (7, 4), (7, 5)),
                       ((0, 3, 4), (1, 7, 4), (7, 5)), ((3, 0), (7, 0), (7, 5)),
                       ((3, 4), (7, 4), (7, 0))):
            with self.subTest(shapes=shapes): self.run_case(shapes, scale=0.5)

    def test_fp16_and_bfloat_use_fp32_derivatives(self):
        for dtype in ('f16', 'bf16'):
            fwd, plan, _, program = self.run_case(((5, 3), (9, 3), (9, 2)), dtype=dtype)
            self.assertTrue(all(a.dtype == np.dtype('f4') for a in program.outputs))
            for spec in plan.kernels:
                if spec.key[0] in {'dp', 'dq', 'dk', 'dv'}:
                    self.assertEqual(spec.schedule.bf16_mode, 'strict')
                    self.assertTrue(all(n.dtype.value == 'f32' for n in spec.kernel.inputs))
            expected_scores = {s.kernel.digest for s in fwd.kernels if s.key[0] == 'score'}
            score_specs = plan.separated_kernels or plan.kernels
            self.assertEqual({s.kernel.digest for s in score_specs if s.key[0] == 'score'}, expected_scores)

    def test_independent_finite_differences(self):
        shapes = ((2, 2), (3, 2), (3, 2))
        forward, backward = self.plans(shapes, scale=0.75, masked=True)
        values = arrays(shapes)
        mask = np.array([[True, False, True], [False, False, False]])
        dy = np.array([[0.7, -0.2], [-0.3, 0.4]], 'f4')
        fwd = forward.build(self.compiler, pool=self.pool).prepare(*values, mask=mask)
        bwd = backward.build(self.compiler, pool=self.pool).prepare(*values, *fwd.outputs, dy, mask=mask)
        with np.errstate(all='ignore'):
            fwd()
            result = bwd()
        inputs = [v.astype('f8') for v in values]
        for parameter, actual in zip(inputs, result):
            numerical = np.empty_like(parameter)
            for index in np.ndindex(parameter.shape):
                saved = parameter[index]
                parameter[index] = saved + 1e-5
                positive = np.sum(forward_reference(*inputs, forward.scale, mask)[0] * dy)
                parameter[index] = saved - 1e-5
                negative = np.sum(forward_reference(*inputs, forward.scale, mask)[0] * dy)
                parameter[index] = saved
                numerical[index] = (positive-negative)/2e-5
            np.testing.assert_allclose(actual, numerical, rtol=2e-3, atol=4e-5)

    def test_strides_metadata_and_no_gradient_aliasing(self):
        shapes = ((5, 3), (9, 3), (9, 2))
        forward, backward = self.plans(shapes)
        values = tuple(a[::-1, ::-1] for a in arrays(shapes))
        dy = np.ones(forward.output_shape, 'f4')[:, ::-1]
        fwd = forward.build(self.compiler, pool=self.pool).prepare(*values)
        executable = backward.build(self.compiler, pool=self.pool)
        guards = tuple(np.full((s[0], s[1]*2), -83, 'f4') for s in shapes)
        outputs = tuple(g[:, ::-2] for g in guards)
        workspace = np.empty((backward.workspace_bytes+7)//8, 'u8').view('u1')
        bwd = executable.prepare(*values, *fwd.outputs, dy, outputs=outputs, workspace=workspace)
        with np.errstate(all='ignore'):
            fwd()
            bwd()
        for actual, expected in zip(outputs, reference(*values, dy, forward.scale)):
            np.testing.assert_allclose(actual, expected, rtol=6e-4, atol=5e-5)
        for guard in guards: np.testing.assert_array_equal(guard[:, ::2], -83)
        workspace.shape = (1, workspace.size)
        with self.assertRaisesRegex(ValueError, 'metadata'): bwd()
        workspace.shape = (-1,)
        fwd.outputs[1].shape = (1, 5)
        with self.assertRaisesRegex(ValueError, 'metadata'): bwd()
        fwd.outputs[1].shape = (5,)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            executable.prepare(*values, *fwd.outputs, dy, outputs=values)
        with self.assertRaisesRegex(ValueError, 'saved state'):
            executable.prepare(*values, fwd.outputs[0].astype('f8'), fwd.outputs[1], dy)
        with self.assertRaisesRegex(ValueError, 'workspace'):
            executable.prepare(*values, *fwd.outputs, dy, workspace=workspace[:-1])

    def test_workspace_bound_preflight_and_score_contract(self):
        small_fwd, small = self.plans(((64, 32), (128, 32), (128, 16)), tile=(32, 32))
        _, large = self.plans(((4, 512, 32), (1, 1024, 32), (1024, 16)), tile=(32, 32))
        self.assertEqual(small.workspace_bytes, large.workspace_bytes)
        self.assertEqual(len(small.kernels), len(large.kernels))
        with self.assertRaisesRegex(ValueError, 'workspace'):
            small.build(self.compiler, pool=self.pool, workspace_limit=small.workspace_bytes-1)
        self.assertFalse(self.fixture.compiled)
        with self.assertRaises(TypeError): plan_attention_backward(object(), compiler=self.compiler)
        with self.assertRaises(ValueError): plan_attention_backward(small_fwd, compiler=self.compiler, matrix_schedule=Schedule())
        with patch('subprocess.run', side_effect=AssertionError('planning compiled')):
            plan_attention_backward(small_fwd, compiler=self.compiler)

    def test_parallel_vector_stages_and_changed_mask(self):
        shapes = ((1, 5, 3), (2, 9, 3), (9, 2))
        forward, _ = self.plans(shapes, masked=True, causal=True)
        vector = Schedule(matrix_engine='sve', tile=(1, 32, 1), threads=2, task_rows=2,
                          output_layout='strided', workspace_reuse=True)
        backward = plan_attention_backward(forward, compiler=self.compiler, vector_schedule=vector)
        values = arrays(shapes)
        dy = np.ones(forward.output_shape, 'f4')
        mask = np.ones((5, 9), bool)
        fwd = forward.build(self.compiler, pool=self.pool).prepare(*values, mask=mask)
        bwd = backward.build(self.compiler, pool=self.pool).prepare(*values, *fwd.outputs, dy, mask=mask)
        for empty in (False, True, False):
            mask[...] = not empty
            with np.errstate(all='ignore'):
                fwd()
                result = bwd()
            for actual, expected in zip(result, reference(*values, dy, forward.scale, mask, True)):
                np.testing.assert_allclose(actual, expected, rtol=6e-4, atol=5e-5)
        self.assertFalse(self.fixture.errors)

    def test_ready_graph_and_saved_state_readonly(self):
        from test_ready_graph import ReadyGraphTests
        fixture = ReadyGraphTests()
        self.addCleanup(fixture.doCleanups)
        _, pool, state, _, _ = fixture.fixture()
        pool.target, pool.cpus = TARGET, (0, 1)
        shapes = ((5, 3), (9, 3), (9, 2))
        forward, backward = self.plans(shapes)
        values = arrays(shapes)
        saved = tuple(a.astype('f4') for a in forward_reference(*values, forward.scale))
        for a in (*values, *saved): a.flags.writeable = False
        dy = np.ones(forward.output_shape, 'f4')
        bwd = backward.build(self.compiler, pool=pool).prepare(*values, *saved, dy, policy='ready')
        for _ in range(2):
            with np.errstate(all='ignore'): result = bwd()
            for actual, expected in zip(result, reference(*values, dy, forward.scale)):
                np.testing.assert_allclose(actual, expected, rtol=6e-4, atol=5e-5)
        self.assertEqual(len(state['graphs']), 1)
        self.assertFalse(self.fixture.errors)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME attention backward validation')
class NativeAttentionBackwardTests(unittest.TestCase):
    def test_coarse_regions_both_backends_precisions_and_replay(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        bfloat16_dtype()
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            shapes = ((1, 33, 17), (2, 49, 17), (49, 13))
            mask = np.ones((33, 49), bool)
            mask[0] = False
            for backend in ('llvm', 'c'):
                for dtype, numpy_dtype in (('f32', 'f4'), ('f16', 'f2'), ('bf16', 'bfloat16')):
                    matrix = Schedule(matrix_engine='sme', output_layout='strided',
                                      bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                    plan = plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2,
                        dtype=dtype, backend=backend, parallelism='regions', tile=(16, 16),
                        masked=True, causal=True, matrix_schedule=matrix)
                    values = arrays(shapes, numpy_dtype)
                    upstream = np.random.default_rng(928).normal(size=plan.output_shape).astype('f4')
                    forward = plan.build(compiler, pool=pool).prepare(*values, mask=mask,
                        buffer_checks='native', dispatch='native')
                    backward = plan_attention_backward(plan, compiler=compiler).build(compiler, pool=pool).prepare(
                        *values, *forward.outputs, upstream, mask=mask, buffer_checks='native', dispatch='native')
                    for _ in range(2):
                        actual, saved = forward()
                        for a, b in zip((actual, saved), forward_reference(*values, plan.scale, mask, True)):
                            np.testing.assert_allclose(a, b, rtol=8e-4, atol=8e-5)
                        gradients = backward()
                        for a, b in zip(gradients, reference(*values, upstream, plan.scale, mask, True)):
                            np.testing.assert_allclose(a, b, rtol=2e-3, atol=3e-4)
                        values[0][...] *= .5

    def test_forward_backward_both_emitters_precisions_and_replays(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        bfloat16_dtype()
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            shapes = ((1, 17, 17), (2, 33, 17), (33, 13))
            mask = np.ones((17, 33), bool)
            mask[0] = False
            mask[1, :32] = False
            for backend in ('llvm', 'c'):
                for dtype, numpy_dtype in (('f32', 'f4'), ('f16', 'f2'), ('bf16', 'bfloat16')):
                    schedule = Schedule(matrix_engine='sme', output_layout='strided', threads=2, task_rows=16,
                                        bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                    fwd_plan = plan_attention(*shapes, compiler=compiler, target=pool.target, workers=2, tile=(16, 16),
                        dtype=dtype, backend=backend, matrix_schedule=schedule, masked=True, causal=True)
                    bwd_plan = plan_attention_backward(fwd_plan, compiler=compiler)
                    values = arrays(shapes, numpy_dtype)
                    dy = np.random.default_rng(871).normal(size=fwd_plan.output_shape).astype('f4')
                    fwd = fwd_plan.build(compiler, pool=pool).prepare(*values, mask=mask,
                        buffer_checks='native', dispatch='native')
                    executable = bwd_plan.build(compiler, pool=pool)
                    for policy, execution in (('auto', 'graph'), ('ready', 'graph'), ('auto', 'loop')):
                        fwd = fwd_plan.build(compiler, pool=pool).prepare(*values, mask=mask,
                            buffer_checks='native', dispatch='native', execution=execution)
                        bwd = executable.prepare(*values, *fwd.outputs, dy, mask=mask, policy=policy, execution=execution,
                            buffer_checks='native', dispatch='native')
                        for _ in range(2):
                            with np.errstate(all='ignore'):
                                fwd()
                                actual = bwd()
                            for a, b in zip(actual, reference(*values, dy, fwd_plan.scale, mask, True)):
                                np.testing.assert_allclose(a, b, rtol=2e-3, atol=3e-4)
                            dy[...] *= -0.5


if __name__ == '__main__': unittest.main()
