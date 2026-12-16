"""Mixed expression planning and real graph dispatch with reference-only callbacks."""

from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, block_scaled_matmul, input_tensor, nn, plan_composition
from test_auto_schedule import TARGET
import test_group


def attention():
    q = input_tensor('q', (2, 3, 5, 16))
    k = input_tensor('k', (2, 1, 7, 16))
    v = input_tensor('v', (2, 1, 7, 9))
    return Kernel('attention', nn.softmax((q @ k.transpose(0, 1, 3, 2)) * 0.25) @ v)


def samples(kernel, seed=739):
    rng = np.random.default_rng(seed)
    return {n.attr('name'): rng.normal(size=n.shape).astype(n.dtype.numpy_name)
            for n in kernel.inputs}


class CompositionTests(unittest.TestCase):
    def setUp(self):
        fixture = test_group.GroupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.compiler, self.pool = fixture, fixture.compiler, fixture.pool

    def plan(self, kernel, **options):
        return plan_composition(kernel, compiler=self.compiler, target=TARGET, workers=2, **options)

    def check(self, kernel, **options):
        plan = self.plan(kernel, **options)
        executable = plan.build(self.compiler, pool=self.pool)
        arrays = samples(kernel)
        program = executable.prepare(**arrays)
        for iteration in range(2):
            if iteration:
                for a in arrays.values(): a[...] = a * 0.5
            with patch.object(self.pool, 'prepare_graph', side_effect=AssertionError('replanned')):
                result = program()
            for actual, expected in zip(result, kernel.interpret(**arrays)):
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
        self.assertFalse(self.fixture.errors)
        self.assertEqual(len(self.fixture.fixture.dispatches), 2)
        return plan, executable, program

    def test_attention_uses_sme_sve_sme_and_one_dispatch(self):
        for backend in ('llvm', 'c'):
            with self.subTest(backend=backend):
                self.fixture.fixture.dispatches.clear()
                plan, exe, program = self.check(attention(), backend=backend)
                self.assertEqual([s.schedule.matrix_engine for s in plan.stages], ['sme', 'sve', 'sme'])
                self.assertEqual(program.graph.dependency_plan.stages, ((0,), (1,), (2,)))
                self.assertGreater(exe.workspace_bytes, plan.estimate.workspace_bytes)
                self.assertIn('mul', [n.op for n in plan.stages[0].kernel.nodes])
                self.assertFalse(any(n.op in {'matmul', 'batched_matmul'} for n in plan.stages[1].kernel.nodes))

    def test_mlp_fuses_operand_preparation_bias_and_relu(self):
        x, a, b = input_tensor('x', (5, 7)), input_tensor('a', (7, 11)), input_tensor('b', (11, 3))
        bias = input_tensor('bias', (11,))
        kernel = Kernel('mlp', ((x + 1) @ a + bias).relu() @ b)
        plan, _, _ = self.check(kernel)
        self.assertEqual([s.schedule.matrix_engine for s in plan.stages], ['sme', 'sme'])
        self.assertIn('select', [n.op for n in plan.stages[0].kernel.nodes])
        dot = next(n for n in plan.stages[0].kernel.nodes if n.op == 'matmul')
        self.assertEqual(dot.args[0].op, 'add')

    def test_unit_axis_matrix_input_preserves_strides_and_public_view(self):
        from test_auto_schedule import offline_compiler
        data = input_tensor('data', (1, 5, 1, 13))
        rhs = input_tensor('rhs', (7, 3))
        view = data.window(3, 1, stride=2, dilation=3).reshape(5, 7)
        graph = Kernel('view_product', (view @ rhs, view))
        for backend in ('llvm', 'c'):
            plan = plan_composition(graph, compiler=offline_compiler(), target=TARGET, backend=backend)
            stage = plan.stages[0]
            self.assertEqual(stage.schedule.matrix_engine, 'sme')
            self.assertEqual({name for name, _ in stage.inputs}, {'data', 'rhs'})
            self.assertEqual(len(plan.output_ids), 2)
            base = np.arange(65, dtype='f4').reshape(data.shape)
            weights = np.arange(21, dtype='f4').reshape(rhs.shape)[::-1]
            for x in (base, base[:, ::-1, :, ::-1], np.broadcast_to(base[..., :1], base.shape)):
                arrays = {'data': x, 'rhs': weights}
                values = {i: arrays[n.attr('name')] for i, n in enumerate(plan.kernel.nodes) if n.op == 'input'}
                for child in plan.stages:
                    result = child.kernel.interpret(**{k: values[i] for k, i in child.inputs})
                    values.update(zip(child.outputs, result))
                for i, expected in zip(plan.output_ids, graph.interpret(**arrays)):
                    np.testing.assert_array_equal(values[i], expected)

    def test_matrix_input_rejects_nonaffine_reshape_padding_and_multiple_taps(self):
        from aks.composition import _matrix_input_view
        x = input_tensor('data', (2, 6))
        for operand in (x.reshape(3, 4), x.window(1, 1, padding=(1, 0)), x.window(1, 2)):
            self.assertIsNone(_matrix_input_view(operand, {}, set()))
        window = x.window(1, 1)
        for materialized, boundaries in (({window: x}, set()), ({}, {window})):
            self.assertIsNone(_matrix_input_view(window.reshape(2, 6), materialized, boundaries))

    def test_matrix_input_exact_widening_after_sliced_window(self):
        from test_auto_schedule import offline_compiler
        for dtype in ('i8', 'u8', 'bf16', 'f16'):
            a = input_tensor('a', (1, 5, 7), dtype)
            b = input_tensor('b', (7, 11), dtype)
            lhs = a.reshape(5, 7).cast('f32')
            rhs = b.cast('f32').window(1, 1, stride=2).reshape(7, 6)
            graph = Kernel('widened_views', lhs @ rhs)
            plan = plan_composition(graph, compiler=offline_compiler(), target=TARGET)
            self.assertEqual(len(plan.stages), 1)
            dot = plan.stages[0].kernel.outputs[0]
            self.assertEqual(dot.op, 'matmul')
            self.assertEqual(dot.dtype.value, 'f32')
            self.assertEqual([n.op for n in dot.args], ['cast', 'cast'])

    def test_root_preservation_fanout_duplicate_and_name_collision(self):
        a, b = input_tensor('_aks_value_2', (3, 5)), input_tensor('b', (5, 3))
        matrix = a @ b
        kernel = Kernel('branches', (matrix, matrix + matrix, matrix.sum(1), matrix))
        plan, _, program = self.check(kernel)
        self.assertEqual(len(plan.stages), 1)
        self.assertEqual(len(plan.stages[0].kernel.outputs), 3)
        self.assertIs(program.outputs[0], program.outputs[-1])
        self.assertEqual(len(set(i for s in plan.stages for i in s.outputs)), 3)

    def test_transposed_intermediate_and_independent_products(self):
        a, b, c = input_tensor('a', (3, 5)), input_tensor('b', (5, 7)), input_tensor('c', (3, 4))
        kernel = Kernel('views', ((a @ b).T @ c, a @ b + 2))
        plan, _, _ = self.check(kernel)
        self.assertEqual([s.schedule.matrix_engine for s in plan.stages], ['sme', 'sme'])
        self.assertEqual(len(plan.stages[0].kernel.outputs), 2)
        self.assertEqual(sum(n.op == 'matmul' for n in plan.stages[0].kernel.nodes), 1)
        self.assertIn('transpose', [n.op for n in plan.stages[1].kernel.nodes])

    def test_symbolic_binding_and_empty_reductions(self):
        a, b = input_tensor('a', ('M', 'K')), input_tensor('b', ('K', 'N'))
        kernel = Kernel('symbolic', (a @ b).sum(1))
        with self.assertRaisesRegex(ValueError, 'bind symbolic'): self.plan(kernel)
        for shape in ((3, 0, 5), (0, 3, 5), (3, 5, 0)):
            m, k, n = shape
            arrays = dict(a=np.ones((m, k), 'f4'), b=np.ones((k, n), 'f4'))
            bound = kernel.bind(arrays)
            plan = self.plan(bound)
            actual = plan.build(self.compiler, pool=self.pool).prepare(**arrays)()
            np.testing.assert_array_equal(actual[0], kernel.interpret(**arrays)[0])
        self.assertFalse(self.fixture.errors)

    def test_budget_includes_intermediates_before_build(self):
        plan = self.plan(attention())
        self.assertGreater(plan.workspace_bytes, plan.estimate.workspace_bytes)
        with self.assertRaisesRegex(ValueError, 'workspace'):
            plan.build(self.compiler, pool=self.pool, workspace_limit=plan.workspace_bytes-1)
        self.assertFalse(self.fixture.compiled)
        with self.assertRaisesRegex(ValueError, 'worker budget'):
            replace(plan, estimate=replace(plan.estimate, workers=3)).build(self.compiler, pool=self.pool)
        for bad in (-1, True):
            with self.assertRaises(ValueError): plan.build(self.compiler, pool=self.pool, workspace_limit=bad)

    def test_strided_outputs_metadata_and_overlap_guards(self):
        kernel = attention()
        exe = self.plan(kernel).build(self.compiler, pool=self.pool)
        arrays = samples(kernel)
        shape = kernel.outputs[0].shape
        backing = np.full((*shape[:-1], shape[-1]*2), -71, 'f4')
        output = backing[..., ::-2]
        scratch = np.empty(exe.workspace_bytes//8, 'u8').view('u1')
        program = exe.prepare(**arrays, outputs=(output,), workspace=scratch)
        program()
        np.testing.assert_allclose(output, kernel.interpret(**arrays)[0], rtol=2e-5, atol=2e-5)
        np.testing.assert_array_equal(backing[..., ::2], -71)
        scratch.shape = (1, scratch.size)
        with self.assertRaisesRegex(ValueError, 'metadata'): program()
        scratch.shape = (-1,)
        program()
        for bad in (scratch[:-1], scratch[1:], scratch.view('f8')):
            with self.assertRaisesRegex(ValueError, 'workspace'): exe.prepare(**arrays, workspace=bad)
        for bad in (np.empty(shape, 'f8'), np.empty((1,), 'f4'), None):
            with self.assertRaisesRegex(ValueError, 'type or shape'): exe.prepare(**arrays, outputs=(bad,))
        a, b = input_tensor('a', (3, 3)), input_tensor('b', (3, 3))
        multistage = self.plan(Kernel('alias', (a @ b).tanh())).build(self.compiler, pool=self.pool)
        values = dict(a=np.ones((3, 3), 'f4'), b=np.ones((3, 3), 'f4'))
        with self.assertRaisesRegex(ValueError, 'overlap inputs'):
            multistage.prepare(**values, outputs=(values['a'],))

    def test_vector_only_pointwise_inplace(self):
        x = input_tensor('x', (3, 9))
        kernel = Kernel('vector', x + 1)
        plan = self.plan(kernel)
        self.assertEqual([s.schedule.matrix_engine for s in plan.stages], ['sve'])
        data = np.ones((3, 9), 'f4')
        program = plan.build(self.compiler, pool=self.pool).prepare(x=data, outputs=(data,))
        program()
        program()
        np.testing.assert_array_equal(data, 3)

    def test_integer_and_half_matrix_compositions(self):
        for dtype in ('i8', 'f16'):
            a, b = input_tensor('a', (3, 5), dtype), input_tensor('b', (5, 7), dtype)
            c = input_tensor('c', (7, 2))
            product = a @ b
            if dtype == 'i8': product = product.cast('f32') * 0.125
            kernel = Kernel('typed', product @ c)
            self.fixture.fixture.dispatches.clear()
            plan, _, _ = self.check(kernel)
            self.assertEqual([s.schedule.matrix_engine for s in plan.stages], ['sme', 'sme'])

    def test_block_scales_computed_by_sve_preserve_group_contract(self):
        a, b = input_tensor('a', (3, 5), 'i8'), input_tensor('b', (5, 7), 'i8')
        sa, sb = input_tensor('sa', (2, 3)), input_tensor('sb', (3, 2))
        c = input_tensor('c', (7, 2))
        kernel = Kernel('quantized', block_scaled_matmul(a, b, sa.abs(), sb, block=(2, 4, 2)) @ c)
        plan, _, _ = self.check(kernel)
        self.assertEqual([s.schedule.matrix_engine for s in plan.stages], ['sve', 'sme', 'sme'])
        self.assertEqual(next(n.attr('block') for n in plan.stages[1].kernel.nodes
                              if n.op == 'block_scaled_matmul'), (2, 4, 2))

    def test_parallel_members_and_ready_dependency_dispatch(self):
        kernel = attention()
        matrix = Schedule(matrix_engine='sme', threads=2, task_rows=16, output_layout='strided')
        plan = self.plan(kernel, matrix_schedule=matrix)
        arrays = samples(kernel)
        arrays['q'] = arrays['q'][..., ::-1]
        exe = plan.build(self.compiler, pool=self.pool)
        for policy in ('auto', 'static', 'dynamic', 'caller'):
            actual = exe.prepare(**arrays, policy=policy)()
            np.testing.assert_allclose(actual[0], kernel.interpret(**arrays)[0], rtol=2e-5, atol=2e-5)
        from test_ready_graph import ReadyGraphTests
        fixture = ReadyGraphTests()
        self.addCleanup(fixture.doCleanups)
        _, pool, state, _, _ = fixture.fixture()
        pool.target, pool.cpus = TARGET, (0, 1)
        program = plan.build(self.compiler, pool=pool).prepare(**arrays, policy='ready')
        np.testing.assert_allclose(program()[0], kernel.interpret(**arrays)[0], rtol=2e-5, atol=2e-5)
        self.assertEqual(len(state['graphs']), 1)
        self.assertFalse(self.fixture.errors)

    def test_independent_branches_stay_independent_and_common_products_shared(self):
        a, b = input_tensor('a', (3, 5)), input_tensor('b', (5, 7))
        c, d = input_tensor('c', (3, 4)), input_tensor('d', (4, 7))
        kernel = Kernel('parallel_branches', ((a @ b).relu(), (c @ d).relu(), (a @ b).sum(1)))
        plan, _, program = self.check(kernel)
        self.assertEqual(len(plan.stages), 2)
        self.assertEqual(sum(n.op == 'matmul' for s in plan.stages for n in s.kernel.nodes), 2)
        self.assertFalse(any(e.source == 0 and e.target == 1 for e in program.graph.dependency_plan.edges))

    def test_sources_survive_partition(self):
        from examples.batched_attention import attention as definition
        traced = definition.trace(input_tensor('q', (2, 3, 5, 16)), input_tensor('k', (2, 1, 7, 16)),
                                  input_tensor('v', (2, 1, 7, 9)))
        plan = self.plan(traced)
        for stage in plan.stages:
            self.assertTrue(stage.kernel.has_sources)
            self.assertTrue(any(n.source.locations for n in stage.kernel.nodes if n.op != 'input'))

    def test_control_flow_regions_are_not_hoisted(self):
        from aks import cond
        flag = input_tensor('flag', (), 'bool')
        x = input_tensor('x', (3, 5))
        selected = cond(flag, lambda a: a + 1, lambda a: a - 1, captures=(x,))
        b = input_tensor('b', (5, 7))
        kernel = Kernel('conditional_input', selected @ b)
        plan = self.plan(kernel)
        self.assertIn('conditional_result', [n.op for n in plan.stages[0].kernel.nodes])
        arrays = samples(kernel)
        program = plan.build(self.compiler, pool=self.pool).prepare(**arrays)
        for value in (False, True):
            arrays['flag'][...] = value
            np.testing.assert_allclose(program()[0], kernel.interpret(**arrays)[0], rtol=2e-5, atol=2e-5)

    def test_planning_is_read_only_and_rejects_invalid_contracts(self):
        with patch('subprocess.run', side_effect=AssertionError('planner compiled')):
            self.plan(attention())
        for options in (dict(backend='cuda'), dict(workers=0), dict(matrix_schedule=Schedule()),
                        dict(vector_schedule=Schedule(matrix_engine='sme')),
                        dict(vector_schedule=Schedule(matrix_engine='sve', math_mode='fast'))):
            arguments = dict(compiler=self.compiler, target=TARGET, workers=2)
            arguments.update(options)
            with self.assertRaises(ValueError): plan_composition(attention(), **arguments)
        a, b = input_tensor('a', (3, 5), 'bf16'), input_tensor('b', (5, 7), 'bf16')
        plan = self.plan(Kernel('strict_bf16', a @ b))
        self.assertTrue(all(stage.schedule.bf16_mode == 'strict' for stage in plan.stages))
        self.assertEqual({node.dtype.value for node in plan.kernel.inputs}, {'bf16'})


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm SME execution')
class NativeCompositionTests(unittest.TestCase):
    def test_attention_dual_backend_and_mutation(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        cpus = CpuTopology.host().select(2)
        with NativePool(2, cpus=cpus, compiler=compiler) as pool:
            kernel = attention()
            arrays = samples(kernel)
            for backend in ('llvm', 'c'):
                plan = plan_composition(kernel, compiler=compiler, target=pool.target, backend=backend, workers=len(cpus))
                for policy in ('auto', 'ready'):
                    program = plan.build(compiler, pool=pool).prepare(**arrays, policy=policy,
                                                                     buffer_checks='native', dispatch='native')
                    for _ in range(2):
                        q, k, v = (arrays[name].astype('f8') for name in ('q', 'k', 'v'))
                        scores = (q @ k.swapaxes(-1, -2)) * 0.25
                        probabilities = np.exp(scores-scores.max(-1, keepdims=True))
                        expected = probabilities / probabilities.sum(-1, keepdims=True) @ v
                        np.testing.assert_allclose(program()[0], expected, rtol=5e-4, atol=5e-5)
                        arrays['q'][...] *= 0.5


if __name__ == '__main__': unittest.main()
