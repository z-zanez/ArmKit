"""Scheduled versioned-storage replay, guards and old/new deployment."""

from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import CpuTopology, Kernel, ProgramBundle, Schedule, export_program, input_tensor
from aks.graph_preparation import _PreparationBinding, _inspect_preparation_bindings
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.testing import guarded_empty
from test_graph_preparation_native import matrices


def legacy_plan(plan):
    graph = plan._graph
    bindings = tuple(_PreparationBinding(c.executable.kernel, c.executable.metadata['metadata'],
                     c.inputs, c.outputs, c.workspace.nbytes) for c in graph.original_calls)
    layout, programs = _inspect_preparation_bindings(bindings, graph.dependency_plan,
        plan._compiler, graph.pool.target, reuse_storage=False)
    return replace(plan, _layout=layout, _programs=programs)


def versioned_graph(compiler, pool, backend, shape, dtype='f32'):
    original, kernels, values, _ = matrices(compiler, pool, dtype, backend, 'both', shape, guarded=False)
    b = values[0]['b']
    x = input_tensor('x', b.shape, 'i8' if dtype in ('i8', 'block') else 'f32')
    update = (x.cast('i32') + 1).cast('i8') if dtype in ('i8', 'block') else x + 0.125
    writer = compiler.build(Kernel('version_step', update), backend=backend,
                            schedule=Schedule(output_layout='strided')).prepare(x=b, outputs=(b,))
    later = tuple(c.executable.prepare(**v) for c, v in zip(original.original_calls, values))
    calls = (*original.original_calls, writer, *later)
    graph = pool.prepare_graph(calls, policy='ready', buffer_checks='native', dispatch='native')
    return graph, kernels, values


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled SME required')
class NativeGraphStorageTests(unittest.TestCase):
    def test_int8_and_grouped_scale_private_storage(self):
        compiler = Compiler()
        with NativePool(3, cpus=CpuTopology.host().select(3), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                for dtype in ('i8', 'block'):
                    original, kernels, values = versioned_graph(compiler, pool, backend, (11, 9, 27), dtype)
                    plan = original.inspect_preparations()
                    old = legacy_plan(plan)
                    self.assertLess(plan.workspace_bytes, old.workspace_bytes)
                    self.assertEqual(plan._layout.dependencies, old._layout.dependencies)
                    if dtype == 'block':
                        self.assertLess(max(x for x in old._layout.private_offsets if x is not None),
                                        old.workspace_bytes)
                    scratch = guarded_empty((plan.workspace_bytes,), 'u1')
                    graph = plan.prepare(workspace=scratch.array, buffer_checks='native', dispatch='native')
                    for _ in range(8):
                        before = [k.interpret(**v)[0] for k, v in zip(kernels, values)]
                        scratch.array.fill(0xA5)
                        for i, c in enumerate(original.original_calls):
                            if i != 2:
                                c.outputs[0].fill(np.nan)
                        graph()
                        scratch.check()
                        after = [k.interpret(**v)[0] for k, v in zip(kernels, values)]
                        for i, expected in zip((0, 1, 3, 4), (*before, *after)):
                            np.testing.assert_array_equal(original.original_calls[i].outputs[0], expected)
                    print('GRAPH_STORAGE_TYPED_PASS', backend, dtype, old.workspace_bytes, plan.workspace_bytes, flush=True)

    def test_data_versions_guards_replay_and_both_bundle_layouts(self):
        compiler = Compiler()
        with tempfile.TemporaryDirectory() as temporary, \
                NativePool(3, cpus=CpuTopology.host().select(3), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                original, kernels, values = versioned_graph(compiler, pool, backend, (9, 13, 23))
                plan = original.inspect_preparations()
                old = legacy_plan(plan)
                self.assertTrue(plan._layout.storage_reuse)
                self.assertLess(plan.workspace_bytes, old.workspace_bytes)
                self.assertEqual(plan._layout.dependencies, old._layout.dependencies)
                inputs = {name: array for name, array in values[0].items()}
                public = {**inputs, **{f'out{i}': c.outputs[0] for i, c in
                          enumerate(original.original_calls) if i != 2}}
                for label, current in (('old', old), ('new', plan)):
                    scratch = guarded_empty((current.workspace_bytes,), 'u1')
                    graph = current.prepare(workspace=scratch.array, buffer_checks='native', dispatch='native')
                    for replay in range(8):
                        inputs['a'] *= -.75
                        before = [k.interpret(**v)[0] for k, v in zip(kernels, values)]
                        scratch.array.fill(0xA5)
                        for i, c in enumerate(original.original_calls):
                            if i != 2:
                                c.outputs[0].fill(np.nan)
                        graph()
                        after = [k.interpret(**v)[0] for k, v in zip(kernels, values)]
                        scratch.check()
                        for i, expected in zip((0, 1, 3, 4), (*before, *after)):
                            np.testing.assert_allclose(original.original_calls[i].outputs[0], expected,
                                                       rtol=3e-3, atol=3e-5)
                    path = Path(temporary) / f'{backend}-{label}'
                    export_program(graph, path, bindings=public)
                    with patch('subprocess.run', side_effect=AssertionError('reload compiled')):
                        bundle = ProgramBundle(path)
                        self.assertEqual(bundle._preparation_layout.to_dict(), current.to_dict())
                        with bundle.prepare(public, pool=pool, buffer_checks='native', dispatch='native') as loaded:
                            before = [k.interpret(**v)[0] for k, v in zip(kernels, values)]
                            loaded()
                            after = [k.interpret(**v)[0] for k, v in zip(kernels, values)]
                            for i, expected in zip((0, 1, 3, 4), (*before, *after)):
                                np.testing.assert_allclose(public[f'out{i}'], expected, rtol=3e-3, atol=3e-5)


if __name__ == '__main__':
    unittest.main()
