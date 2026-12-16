"""Demand-specialized packing through graph planning, rebinding and deployment."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.composition import _prepare_composition_buffers
from aks.composition_layout import _column_export_candidates
from aks.composition_preparation import _inspect_composition_preparations
from aks.graph_preparation import (_PreparationBinding, _inspect_preparation_bindings,
                                   _graph_stage_sources)
from aks.tuning import _composition_plan
from test_auto_schedule import TARGET, offline_compiler
from test_composition_layout import config
from test_graph_preparation import dependency, ancestors


def composition_case():
    x, a = input_tensor('x', (17, 19)), input_tensor('a', (19, 23))
    b, c, d = input_tensor('b', (23, 11)), input_tensor('c', (23, 13)), input_tensor('d', (19, 15))
    residual = input_tensor('residual', (17, 23))
    first = x @ a + residual
    kernel = Kernel('demand_composition', (first @ b, first @ c, x @ d))
    rng = np.random.default_rng(837)
    values = {n.attr('name'): np.array(rng.normal(0, .1, n.shape), dtype='f4',
              order='F' if n.attr('name') == 'residual' else 'C') for n in kernel.inputs}
    return kernel, values


def reference(values):
    v = {name: a.astype('f8') for name, a in values.items()}
    first = v['x'] @ v['a'] + v['residual']
    return first @ v['b'], first @ v['c'], v['x'] @ v['d']


class DemandGraphTests(unittest.TestCase):
    def test_mixed_consumers_only_remove_dead_regions_and_preserve_edges(self):
        compiler = offline_compiler()
        from test_preparation_demand import case
        program, arrays, _ = case(column_input=False)
        arrays = tuple(np.asfortranarray(a) if n.attr('name') == 'residual' else a
                       for n, a in zip(program.kernel.inputs, arrays))
        for backend in ('c', 'llvm'):
            _, _, metadata = compiler._source(program.kernel, backend, program.schedule, TARGET)
            calls = tuple(_PreparationBinding(program.kernel, metadata, arrays,
                (np.empty(program.kernel.outputs[0].shape, 'f4', order=order),), program.workspace_bytes)
                for order in ('F', 'C'))
            edges = dependency(2, ((0, 1),))
            layout, programs = _inspect_preparation_bindings(calls, edges, compiler, TARGET)
            old, old_programs = _inspect_preparation_bindings(calls, edges, compiler, TARGET, prune_unused=False)
            self.assertEqual(layout.to_dict()['version'], 4)
            self.assertTrue(layout.unused_regions[0])
            self.assertFalse(layout.unused_regions[1])
            self.assertTrue(layout.direct_regions)
            self.assertLessEqual(layout.workspace_bytes, old.workspace_bytes)
            self.assertEqual(len(layout.groups), len(old.groups)-1)
            reach = ancestors(layout.dependencies)
            self.assertIn(layout.nodes.index(('call', 0)), reach[layout.nodes.index(('call', 1))])
            emitted = tuple(_graph_stage_sources(layout, programs, TARGET, compiler))
            previous = tuple(_graph_stage_sources(old, old_programs, TARGET, compiler))
            self.assertEqual(len(emitted), len(previous)-1)
            for node, spec, source, _ in emitted:
                self.assertTrue(source)
                if node == ('call', 0):
                    self.assertFalse(spec.program.preparations)
            # An unshared ordinary call is never specialized or reallocated.
            single, _ = _inspect_preparation_bindings(calls[:1], dependency(1), compiler, TARGET)
            self.assertFalse(single.unused_regions)
            self.assertEqual(single.workspace_bytes, 0)

    def test_allocation_free_preflight_matches_bound_strides_and_falls_back(self):
        kernel, values = composition_case()
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        ordinary = _composition_plan(config(), compiler, kernel, TARGET, pool)
        columns = _column_export_candidates(ordinary, values)
        self.assertTrue(columns)
        plan = _composition_plan(config(columns, shared=True), compiler, kernel, TARGET, pool)
        with patch('numpy.empty', side_effect=AssertionError('preflight allocated')), \
                patch('subprocess.run', side_effect=AssertionError('preflight compiled')):
            preflight = _inspect_composition_preparations(plan, values)
        self.assertTrue(preflight.layout.unused_regions)
        self.assertEqual(preflight.saved_preparation_executions, 1)
        arrays, destinations, scratch, _, _ = _prepare_composition_buffers(plan, values, None, None)
        bindings = []
        for stage, inputs, outputs, estimate in zip(plan.stages, arrays, destinations, plan.estimate.members):
            _, _, metadata = compiler._source(stage.kernel, plan.backend, stage.schedule, TARGET)
            bindings.append(_PreparationBinding(stage.kernel, metadata,
                tuple(inputs[n.attr('name')] for n in stage.kernel.inputs), outputs, estimate.workspace_bytes))
        from aks.graph import _plan_accesses
        accesses = [SimpleNamespace(inputs=call.inputs, outputs=call.writes, workspace=storage)
                    for call, storage in zip(bindings, scratch)]
        deps = _plan_accesses(accesses, dependencies=plan.dependencies)
        actual, _ = _inspect_preparation_bindings(bindings, deps, compiler, TARGET)
        self.assertEqual(actual, preflight.layout)
        changed = dict(values, residual=np.array(values['residual'], order='C'))
        fallback = _inspect_composition_preparations(plan, changed)
        self.assertFalse(fallback.layout.unused_regions)
        self.assertNotEqual(fallback.layout, preflight.layout)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeDemandGraphTests(unittest.TestCase):
    def test_mixed_layout_graph_poison_guards_mutation_and_reload(self):
        from aks import CpuTopology, ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'demand-graph'
        root.mkdir(parents=True, exist_ok=False)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='single-numa'), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                from test_sme_column_epilogue import expression
                kernel = expression(kind='residual')
                exe = compiler.build(kernel, schedule=Schedule(matrix_engine='sme', output_layout='strided'),
                                     backend=backend, target=pool.target)
                rng = np.random.default_rng(238)
                values = {n.attr('name'): np.array(rng.normal(0, .1, n.shape), dtype='f4',
                          order='F' if n.attr('name') == 'residual' else 'C') for n in kernel.inputs}
                outputs, guards = [], []
                for order in ('F', 'C'):
                    shape = kernel.outputs[0].shape
                    guard = np.full(np.prod(shape)+32, np.nan, 'f4')
                    outputs.append(guard[16:-16].reshape(shape, order=order))
                    guards.append(guard)
                calls = tuple(exe.prepare(**values, outputs=(out,)) for out in outputs)
                ordinary = pool.prepare_graph(calls, policy='ready', buffer_checks='native', dispatch='native')
                plan = ordinary.inspect_preparations()
                self.assertTrue(plan._layout.unused_regions[0])
                self.assertFalse(plan._layout.unused_regions[1])
                self.assertTrue(plan._layout.direct_regions)
                guard = np.full((plan.workspace_bytes+7)//8+16, 0xA5A5A5A5A5A5A5A5, 'u8').view('u1')
                graph = plan.prepare(workspace=guard[64:64+plan.workspace_bytes], buffer_checks='native', dispatch='native')
                def check():
                    for actual, wanted in zip(outputs, expected):
                        np.testing.assert_array_equal(actual, wanted)
                    self.assertTrue(np.all(guard[:64] == 0xA5) and np.all(guard[64+plan.workspace_bytes:] == 0xA5))
                    for storage in guards:
                        self.assertTrue(np.all(np.isnan(storage[:16])) and np.all(np.isnan(storage[-16:])))
                for step in range(3):
                    for array in values.values(): array *= .5
                    values['residual'] += .01
                    ordinary()
                    expected = tuple(out.copy() for out in outputs)
                    for out in outputs: out.fill(np.nan)
                    graph()
                    check()
                bindings = dict(values, out0=outputs[0], out1=outputs[1])
                directory = root/backend
                export_program(graph, directory, bindings=bindings)
                with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                    with ProgramBundle(directory).prepare(bindings, pool=pool) as restored:
                        values['residual'] += .2
                        ordinary()
                        expected = tuple(out.copy() for out in outputs)
                        for out in outputs: out.fill(np.nan)
                        restored()
                        check()
                outputs[0].strides = (0, 0)
                with self.assertRaises(ValueError): graph()

    def test_composition_rebind_keeps_mutable_values_and_falls_back(self):
        from aks import CpuTopology, ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.tuning import _build_candidate
        compiler = Compiler()
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'demand-composition'
        root.mkdir(parents=True, exist_ok=False)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='single-numa'), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                kernel, values = composition_case()
                plan = _composition_plan(config(backend=backend), compiler, kernel, pool.target, pool)
                columns = _column_export_candidates(plan, values)
                chosen = config(columns, shared=True, backend=backend)
                compiled = _build_candidate(chosen, compiler, kernel, pool.target, pool, values)
                self.assertTrue(compiled._preparation.preflight.layout.unused_regions)
                with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('rebind compiled')):
                    for step, order in enumerate(('F', 'C', 'F')):
                        fresh = {name: np.array(a, order=order if name == 'residual' else 'C')
                                 for name, a in values.items()}
                        call = compiled.prepare(**fresh, buffer_checks='native', dispatch='native')
                        self.assertEqual(hasattr(call.graph, 'preparation_plan'), order == 'F')
                        for array in fresh.values(): array *= .5
                        for out in call.outputs: out.fill(np.nan)
                        for actual, wanted in zip(call(), reference(fresh)):
                            np.testing.assert_allclose(actual, wanted, rtol=5e-4, atol=5e-5)
                        bindings = dict(fresh, **{'out'+str(i): out for i, out in enumerate(call.outputs)})
                        directory = root/(backend+'-'+str(step))
                        export_program(call.graph, directory, bindings=bindings)
                        with ProgramBundle(directory).prepare(bindings, pool=pool) as restored:
                            fresh['residual'] += .05
                            for out in call.outputs: out.fill(np.nan)
                            restored()
                            for actual, wanted in zip(call.outputs, reference(fresh)):
                                np.testing.assert_allclose(actual, wanted, rtol=5e-4, atol=5e-5)


if __name__ == '__main__': unittest.main()
