"""Cross-engine composition must execute each source update exactly once."""
import os
import unittest

import numpy as np

from aks import (Kernel, Schedule, atomic_add, atomic_load, buffer_input,
                 input_tensor, kernel, plan_composition)
from aks.graph import _dependency_plan
from aks.ir import as_tensor
from aks.source_memory import memory_operation
from test_auto_schedule import TARGET, offline_compiler
import test_group


@kernel
def ordered_product(a, b, state):
    first = atomic_add(state, 0, 1.0)
    product = (a * first) @ b
    second = atomic_add(state, 0, product.sum(1).sum(0))
    return product, first, second, atomic_load(state, 0)


@kernel
def conditional_product(a, b, state, enabled):
    old = 0.0
    if enabled:
        old = atomic_add(state, 0, 1.0)
    return (a * old) @ b, old


@kernel
def loop_product(a, b, state, count):
    total = 0.0
    for i in range(count):
        total = total + atomic_add(state, 0, 1.0)
    return (a * total) @ b, atomic_load(state, 0)


def bindings(function):
    values = dict(a=np.arange(4, dtype='f4').reshape(2, 2), b=np.ones((2, 2), 'f4'),
                  state=np.array([2, 19], 'f4'), enabled=np.array(True), count=np.array(3, 'i4'))
    args = {name: (buffer_input(name, value.shape, 'f32') if name == 'state'
            else input_tensor(name, value.shape, {'float32': 'f32', 'int32': 'i32', 'bool': 'bool'}[value.dtype.name]))
            for name, value in values.items()}
    return function.trace(*(args[name] for name in function.signature.parameters)), values


def plan(graph, backend='llvm', compiler=None):
    return plan_composition(graph, compiler=compiler or offline_compiler(), target=TARGET, backend=backend,
        workers=2, matrix_schedule=Schedule(matrix_engine='sme'),
        vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1)))


def execute_stages(p, values):
    arrays = {i: values[n.attr('name')] for i, n in enumerate(p.kernel.nodes)
              if n.op in {'input', 'buffer_input'}}
    order = _dependency_plan(len(p.stages), {pair: {'explicit'} for pair in p.dependencies})
    for wave in order.stages:
        for i in reversed(wave):
            stage = p.stages[i]
            results = stage.kernel.interpret(**{name: arrays[index] for name, index in stage.inputs})
            arrays.update(zip(stage.outputs, results))
    return tuple(arrays[i] for i in p.output_ids)


class MutableCompositionTests(unittest.TestCase):
    def test_shared_update_is_not_recomputed_by_later_stage(self):
        ref = buffer_input('state', (2,))
        old = memory_operation(as_tensor(0, 'i32'), ref, 0, 1., operation='add', order='acq_rel')
        a, b = input_tensor('a', (2, 2)), input_tensor('b', (2, 2))
        graph = Kernel('shared_mutation', ((a * old) @ b, old))
        for backend in ('c', 'llvm'):
            p = plan(graph, backend)
            self.assertEqual(sum(n.op == 'memory_add' for s in p.stages for n in s.kernel.nodes), 1)
            values = dict(a=np.ones((2, 2), 'f4'), b=np.ones((2, 2), 'f4'), state=np.array([2, 19], 'f4'))
            actual = execute_stages(p, values)
            np.testing.assert_array_equal(actual[0], 4)
            self.assertEqual(int(actual[1]), 2)
            np.testing.assert_array_equal(values['state'], [3, 19])
            for s in p.stages:
                Kernel.from_json(s.kernel.to_json())

    def test_source_tokens_condition_and_loop_preserve_effects_and_snapshots(self):
        for function in (ordered_product, conditional_product, loop_product):
            graph, initial = bindings(function)
            for backend in ('c', 'llvm'):
                p = plan(graph, backend)
                for enabled in (True, False):
                    values = {k: v.copy() for k, v in initial.items()}
                    values['enabled'][...] = enabled
                    if function is loop_product and not enabled: values['count'][...] = 0
                    reference = {k: v.copy() for k, v in values.items() if k in {n.attr('name') for n in graph.inputs}}
                    expected = graph.interpret(**reference)
                    actual = execute_stages(p, values)
                    for a, b in zip(actual, expected): np.testing.assert_array_equal(a, b)
                    np.testing.assert_array_equal(values['state'], reference['state'])
                    for stage in p.stages: Kernel.from_json(stage.kernel.to_json())

    def test_managed_graph_preflight_and_replay_use_same_mutation_contract(self):
        from aks.composition_preparation import _inspect_composition_preparations
        fixture = test_group.GroupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        graph, values = bindings(ordered_product)
        values = {n.attr('name'): values[n.attr('name')] for n in graph.inputs}
        p = plan(graph, compiler=fixture.compiler)
        _inspect_composition_preparations(p, values)
        call = p.build(fixture.compiler, pool=fixture.pool).prepare(**values)
        reference = {k: v.copy() for k, v in values.items()}
        for _ in range(2):
            expected = graph.interpret(**reference)
            actual = call()
            for a, b in zip(actual, expected): np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(values['state'], reference['state'])
        self.assertFalse(fixture.errors)

    def test_mutable_stage_llvm_verifies_and_roundtrips(self):
        from llvmlite import binding
        compiler = offline_compiler()
        for function in (ordered_product, conditional_product, loop_product):
            graph, _ = bindings(function)
            for stage in plan(graph).stages:
                source, _, _ = compiler._source(stage.kernel, 'llvm', stage.schedule, TARGET)
                binding.parse_assembly(source).verify()
                self.assertEqual(Kernel.from_json(stage.kernel.to_json()).digest, stage.kernel.digest)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled SME/SVE compiler required')
class NativeMutableCompositionTests(unittest.TestCase):
    def test_dual_backend_effects_cross_real_sme_stages(self):
        from aks.runtime import Compiler
        from aks.pool import NativePool
        from aks.target import Target
        compiler = Compiler()
        with NativePool(2, compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                graph, values = bindings(ordered_product)
                values = {n.attr('name'): values[n.attr('name')] for n in graph.inputs}
                p = plan_composition(graph, compiler=compiler, target=Target.host(), backend=backend,
                    workers=2, matrix_schedule=Schedule(matrix_engine='sme'),
                    vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1)))
                call = p.build(compiler, pool=pool).prepare(**values)
                reference = {k: v.copy() for k, v in values.items()}
                expected = graph.interpret(**reference)
                for a, b in zip(call(), expected): np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(values['state'], reference['state'])


if __name__ == '__main__': unittest.main()
