"""Checked effects retain order through SME/SVE stage partition and deployment."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, KernelAssertionError, input_tensor, jit, kernel, load_function, plan_composition
from aks.assertions import after, assertion, assertion_messages
from aks.composition_preparation import _inspect_composition_preparations
from aks.control_flow import conditional_key
from aks.graph import _dependency_plan
from aks.ir import as_tensor
from test_auto_schedule import TARGET, offline_compiler


@kernel
def checked_product(a, b, valid):
    assert valid, 'product rejected'
    return a @ b


@kernel
def checked_chain(a, b, c, valid, threshold):
    assert valid, 'first check'
    hidden = a @ b
    assert hidden.sum(1).sum(0) > threshold, 'hidden check'
    return (hidden @ c).relu(), hidden.sum(1)


@kernel
def conditional_product(a, b, valid, flag):
    if flag:
        assert valid, 'branch check'
        a = a + 1
    else:
        a = a - 1
    return a @ b


@kernel
def loop_product(a, b, limit):
    i = 0
    while i < limit:
        assert i < 2, 'loop check'
        a = a + 1
        i += 1
    return a @ b


def values():
    return dict(a=np.arange(15, dtype='f4').reshape(3, 5) / 16,
                b=np.arange(35, dtype='f4').reshape(5, 7) / 16,
                c=np.arange(14, dtype='f4').reshape(7, 2) / 16,
                valid=np.array(True), threshold=np.array(-1., 'f4'), flag=np.array(True), limit=np.array(2, 'i4'))


def trace(function, arrays):
    from aks.jit import _NUMPY_TYPES
    return function.trace(*(input_tensor(name, arrays[name].shape, _NUMPY_TYPES[arrays[name].dtype.name])
                            for name in function.signature.parameters))


def execute_reference_stages(plan, arrays, executed):
    bindings = {i: arrays[node.attr('name')] for i, node in enumerate(plan.kernel.nodes) if node.op == 'input'}
    dag = _dependency_plan(len(plan.stages), {pair: {'explicit'} for pair in plan.dependencies})
    for wave in dag.stages:
        for index in reversed(wave):
            stage = plan.stages[index]
            executed.append(index)
            outputs = stage.kernel.interpret(**{name: bindings[node] for name, node in stage.inputs})
            bindings.update(zip(stage.outputs, outputs))
    return tuple(bindings[node] for node in plan.output_ids)


def predecessors(plan, index):
    direct = {source for source, target in plan.dependencies if target == index}
    return direct.union(*(predecessors(plan, source) for source in direct))


class EffectCompositionTests(unittest.TestCase):
    def plan(self, graph, backend='llvm'):
        return plan_composition(graph, compiler=offline_compiler(), target=TARGET, backend=backend, workers=2)

    def check(self, graph, arrays, expected):
        for backend in ('llvm', 'c'):
            with self.subTest(backend=backend):
                plan = self.plan(graph, backend)
                actual = execute_reference_stages(plan, arrays, [])
                for a, b in zip(actual, expected):
                    np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5)
                self.assertTrue(any(stage.schedule.matrix_engine == 'sme' for stage in plan.stages))
                self.assertFalse(any(node.op in ('assertion', 'after') for stage in plan.stages
                                     if stage.schedule.matrix_engine == 'sme' for node in stage.kernel.semantic_nodes))
        return plan

    def test_guarded_inputs_remain_views_and_failure_precedes_matrix(self):
        arrays = values()
        graph = trace(checked_product, arrays)
        plan = self.check(graph, arrays, (arrays['a'] @ arrays['b'],))
        matrix = next(i for i, stage in enumerate(plan.stages) if stage.schedule.matrix_engine == 'sme')
        self.assertEqual(sum(stage.schedule.matrix_engine == 'sve' for stage in plan.stages), 2)
        self.assertEqual([node.op for node in plan.stages[matrix].kernel.nodes], ['input', 'input', 'matmul'])
        checks = {i for i, stage in enumerate(plan.stages) if any(n.op == 'assertion' for n in stage.kernel.nodes)}
        self.assertTrue(checks <= predecessors(plan, matrix))
        arrays['valid'][...] = False
        executed = []
        with self.assertRaisesRegex(KernelAssertionError, 'product rejected'):
            execute_reference_stages(plan, arrays, executed)
        self.assertNotIn(matrix, executed)

    def test_intermediate_check_orders_two_products(self):
        arrays = values()
        hidden = arrays['a'] @ arrays['b']
        plan = self.check(trace(checked_chain, arrays), arrays, (np.maximum(hidden @ arrays['c'], 0), hidden.sum(1)))
        matrices = [i for i, stage in enumerate(plan.stages) if stage.schedule.matrix_engine == 'sme']
        checks = [i for i, stage in enumerate(plan.stages) if any(n.op == 'assertion' for n in stage.kernel.nodes)]
        self.assertEqual(len(matrices), 2)
        self.assertEqual(len(checks), 2)
        self.assertIn(checks[0], predecessors(plan, matrices[0]))
        self.assertIn(matrices[0], predecessors(plan, checks[1]))
        self.assertIn(checks[1], predecessors(plan, matrices[1]))
        arrays['threshold'][...] = 1e6
        executed = []
        with self.assertRaisesRegex(KernelAssertionError, 'hidden check'):
            execute_reference_stages(plan, arrays, executed)
        self.assertIn(matrices[0], executed)
        self.assertNotIn(matrices[1], executed)
        arrays['valid'][...] = False
        with self.assertRaisesRegex(KernelAssertionError, 'first check'):
            execute_reference_stages(plan, arrays, [])

    def test_condition_stays_lazy_and_outputs_share_one_region(self):
        arrays = values()
        graph = trace(conditional_product, arrays)
        plan = self.check(graph, arrays, ((arrays['a'] + 1) @ arrays['b'],))
        region_stages = [stage for stage in plan.stages if any(n.op == 'conditional_result' for n in stage.kernel.nodes)]
        self.assertEqual(len(region_stages), 1)
        keys = {conditional_key(n) for n in region_stages[0].kernel.nodes if n.op == 'conditional_result'}
        self.assertEqual(len(keys), 1)
        arrays['flag'][...] = False
        arrays['valid'][...] = False
        np.testing.assert_allclose(execute_reference_stages(plan, arrays, [])[0], (arrays['a'] - 1) @ arrays['b'])
        arrays['flag'][...] = True
        with self.assertRaisesRegex(KernelAssertionError, 'branch check'):
            execute_reference_stages(plan, arrays, [])

    def test_loop_effects_keep_dynamic_iteration_and_shared_state(self):
        arrays = values()
        plan = self.check(trace(loop_product, arrays), arrays, ((arrays['a'] + 2) @ arrays['b'],))
        self.assertEqual(sum(any(n.op == 'while_result' for n in stage.kernel.nodes) for stage in plan.stages), 1)
        arrays['limit'][...] = 0
        np.testing.assert_allclose(execute_reference_stages(plan, arrays, [])[0], arrays['a'] @ arrays['b'])
        arrays['limit'][...] = 3
        with self.assertRaisesRegex(KernelAssertionError, 'loop check'):
            execute_reference_stages(plan, arrays, [])

    def test_explicit_after_guards_value_without_operand_wrappers(self):
        a, b, valid = input_tensor('a', (3, 5)), input_tensor('b', (5, 7)), input_tensor('valid', (), 'bool')
        token = assertion(as_tensor(0, 'i32'), valid, 'explicit guard', 'test:1')
        graph = Kernel('explicit_effect', after(token, a @ b))
        plan = self.check(graph, values(), (values()['a'] @ values()['b'],))
        matrix = next(i for i, stage in enumerate(plan.stages) if stage.schedule.matrix_engine == 'sme')
        self.assertIn(0, predecessors(plan, matrix))

    def test_previous_check_guards_computation_of_next_predicate(self):
        a, b, valid = input_tensor('a', (3, 5)), input_tensor('b', (5, 7)), input_tensor('valid', (), 'bool')
        first = assertion(as_tensor(0, 'i32'), valid, 'first raw check', 'test:3')
        second = assertion(first, (a @ b).sum(1).sum(0) > 0, 'second raw check', 'test:4')
        plan = self.plan(Kernel('raw_checks', after(second, a)))
        arrays = values()
        arrays['valid'][...] = False
        executed = []
        with self.assertRaisesRegex(KernelAssertionError, 'first raw check'):
            execute_reference_stages(plan, arrays, executed)
        self.assertFalse(any(plan.stages[index].schedule.matrix_engine == 'sme' for index in executed))

    def test_default_source_jit_selects_checked_composition(self):
        import test_jit_function
        fixture = test_jit_function.JITFunctionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        arrays = values()
        arguments = tuple(arrays[name] for name in checked_chain.signature.parameters)
        for backend in ('llvm', 'c'):
            with fixture.wrap(checked_chain, backend=backend, pool=fixture.fixture.pool) as function:
                compiled = function.compile(*arguments)
                self.assertIsNone(compiled.schedule)
                self.assertTrue(compiled.executable.plan.dependencies)
                hidden = arrays['a'] @ arrays['b']
                for actual, expected in zip(compiled(*arguments), (np.maximum(hidden @ arrays['c'], 0), hidden.sum(1))):
                    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)

    def test_empty_outputs_do_not_erase_guard(self):
        for m, k, n in ((0, 5, 7), (3, 0, 7), (3, 5, 0)):
            arrays = dict(a=np.ones((m, k), 'f4'), b=np.ones((k, n), 'f4'), valid=np.array(False))
            for backend in ('llvm', 'c'):
                plan = self.plan(trace(checked_product, arrays), backend)
                with self.assertRaisesRegex(KernelAssertionError, 'product rejected'):
                    execute_reference_stages(plan, arrays, [])

    def test_preflight_and_runtime_forward_the_same_explicit_edges(self):
        arrays = values()
        graph = trace(checked_chain, arrays)
        arrays = {node.attr('name'): arrays[node.attr('name')] for node in graph.inputs}
        plan = self.plan(graph)
        from aks.graph import _plan_accesses
        with patch('aks.composition_preparation._plan_accesses', wraps=_plan_accesses) as planner:
            _inspect_composition_preparations(plan, arrays)
        self.assertEqual(planner.call_args.kwargs['dependencies'], plan.dependencies)
        from aks.composition import CompiledComposition
        from types import SimpleNamespace
        from unittest.mock import Mock
        fake = Mock()
        fake.prepare.return_value = SimpleNamespace(_retain_buffer_metadata=lambda _: None)
        CompiledComposition(plan, fake).prepare(**arrays)
        self.assertEqual(fake.prepare.call_args.kwargs['dependencies'], plan.dependencies)

    def test_both_emitted_llvm_modules_verify(self):
        from llvmlite import binding
        compiler = offline_compiler()
        for function in (checked_product, checked_chain, conditional_product, loop_product):
            plan = self.plan(trace(function, values()))
            for stage in plan.stages:
                source, _, _ = compiler._source(stage.kernel, 'llvm', stage.schedule, TARGET)
                binding.parse_assembly(source).verify()

    def test_assertion_status_collisions_are_checked_across_stages(self):
        graph = trace(checked_chain, values())
        with patch('aks.assertions.assertion_status', return_value=0x40000001):
            with self.assertRaisesRegex(ValueError, 'collision'):
                self.plan(graph)

    def test_other_matrix_types_retain_existing_contracts(self):
        from aks import Schedule
        arrays = values()
        for dtype in ('i8', 'f16', 'bf16'):
            graph = checked_product.trace(input_tensor('a', (3, 5), dtype), input_tensor('b', (5, 7), dtype),
                                          input_tensor('valid', (), 'bool'))
            options = {'matrix_schedule': Schedule(matrix_engine='sme', output_layout='strided', bf16_mode='sme-standard')} if dtype == 'bf16' else {}
            for backend in ('llvm', 'c'):
                plan = plan_composition(graph, compiler=offline_compiler(), target=TARGET, backend=backend, **options)
                matrix = next(stage for stage in plan.stages if stage.schedule.matrix_engine == 'sme')
                self.assertEqual(matrix.kernel.outputs[0].dtype.value, 'i32' if dtype == 'i8' else 'f32')
                self.assertEqual(matrix.schedule.bf16_mode, 'sme-standard' if dtype == 'bf16' else 'strict')

    def test_independent_branch_is_not_forced_behind_check(self):
        a, b = input_tensor('a', (3, 5)), input_tensor('b', (5, 7))
        c, d = input_tensor('c', (7, 2)), input_tensor('d', (2, 4))
        valid = input_tensor('valid', (), 'bool')
        token = assertion(as_tensor(0, 'i32'), valid, 'independent guard', 'test:2')
        plan = self.plan(Kernel('independent', (after(token, a @ b), c @ d)))
        check = next(i for i, stage in enumerate(plan.stages) if assertion_messages(stage.kernel))
        matrices = [i for i, stage in enumerate(plan.stages) if stage.schedule.matrix_engine == 'sme']
        self.assertIn(check, predecessors(plan, matrices[0]))
        self.assertNotIn(check, predecessors(plan, matrices[1]))

    def test_runtime_graph_reuse_and_workspace_preflight_with_reference_callbacks(self):
        import test_group
        fixture = test_group.GroupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        arrays = values()
        graph = trace(checked_chain, arrays)
        arrays = {node.attr('name'): arrays[node.attr('name')] for node in graph.inputs}
        for backend in ('llvm', 'c'):
            plan = plan_composition(graph, compiler=fixture.compiler, target=TARGET, backend=backend, workers=2)
            compiled = plan.build(fixture.compiler, pool=fixture.pool)
            for stage, child in zip(plan.stages, compiled.executable.children):
                _, _, metadata = fixture.compiler._source(stage.kernel, backend, stage.schedule, TARGET)
                child.metadata = dict(metadata=metadata)
            call = compiled.prepare(**arrays)
            explicit = {(edge.source, edge.target) for edge in call.graph.dependency_plan.edges if 'explicit' in edge.reasons}
            self.assertEqual(explicit, set(plan.dependencies))
            for _ in range(2):
                result = call()
                hidden = arrays['a'] @ arrays['b']
                for actual, expected in zip(result, (np.maximum(hidden @ arrays['c'], 0), hidden.sum(1))):
                    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
                arrays['a'][...] *= .5
            preflight = _inspect_composition_preparations(plan, arrays)
            bound = call.graph.inspect_preparations(compiler=fixture.compiler)
            preflight.verify(bound)
        self.assertFalse(fixture.errors)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled native target required')
class NativeEffectCompositionTests(unittest.TestCase):
    def test_failure_stops_matrix_and_replay_recovers(self):
        from aks import CpuTopology
        from aks.pool import NativePool, PoolError
        from aks.runtime import Compiler
        compiler = Compiler()
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                arrays = values()
                graph = trace(checked_product, arrays)
                arrays = {node.attr('name'): arrays[node.attr('name')] for node in graph.inputs}
                plan = plan_composition(graph, compiler=compiler, target=pool.target, backend=backend, workers=2)
                prepared = plan.build(compiler, pool=pool).prepare(**arrays, buffer_checks='native', dispatch='native')
                matrix = next(i for i, stage in enumerate(plan.stages) if stage.schedule.matrix_engine == 'sme')
                destination = prepared.graph.original_calls[matrix].outputs[0]
                destination.fill(-777)
                arrays['valid'][...] = False
                with self.assertRaises(PoolError) as error:
                    prepared()
                self.assertIn(error.exception.task_status, assertion_messages(graph))
                np.testing.assert_array_equal(destination, -777)
                arrays['valid'][...] = True
                np.testing.assert_allclose(prepared()[0], arrays['a'] @ arrays['b'], rtol=2e-5, atol=2e-5)
                print('NATIVE_EFFECT_GUARD_PASS', backend, flush=True)

    def test_default_source_composition_regions_and_compiler_free_export(self):
        for backend in ('llvm', 'c'):
            for source in (checked_chain, conditional_product, loop_product):
                arrays = values()
                arguments = tuple(arrays[name] for name in source.signature.parameters)
                expected = source.trace(*(input_tensor(name, value.shape, 'bool' if value.dtype.kind == 'b' else
                    'i32' if value.dtype.kind == 'i' else 'f32') for name, value in zip(source.signature.parameters, arguments))).interpret(
                    **dict(zip(source.signature.parameters, arguments)))
                with tempfile.TemporaryDirectory() as temporary:
                    destination = Path(temporary) / 'function'
                    with jit(source, backend=backend) as function:
                        compiled = function.compile(*arguments)
                        self.assertIsNone(compiled.schedule)
                        self.assertTrue(compiled.executable.plan.dependencies)
                        with compiled.prepare(*arguments) as call:
                            actual = call()
                            actual = actual if isinstance(actual, tuple) else (actual,)
                            for a, b in zip(actual, expected):
                                np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5)
                            call.export(destination)
                    with patch('aks.runtime.Compiler.__init__', side_effect=AssertionError('compiler used by consumer')):
                        with load_function(destination) as deployed:
                            actual = deployed(*arguments)
                            actual = actual if isinstance(actual, tuple) else (actual,)
                            for a, b in zip(actual, expected):
                                np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5)
                print('NATIVE_EFFECT_COMPOSITION_PASS', backend, source.__name__, flush=True)


if __name__ == '__main__':
    unittest.main()
