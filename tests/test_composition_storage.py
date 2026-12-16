"""Partial-order intermediate reuse without new execution dependencies."""

from dataclasses import dataclass
import math
import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from aks import Kernel, input_tensor, plan_composition
from aks.composition import CompositionPlan
from aks.runtime import workspace_layout
import test_composition as fixtures


@dataclass(frozen=True)
class DisjointPlan(CompositionPlan):
    @property
    def intermediate_layout(self):
        return workspace_layout(math.prod(self.kernel.nodes[i].shape) *
                                np.dtype(self.kernel.nodes[i].dtype.numpy_name).itemsize
                                for i in self.intermediate_ids)


def expression(kind):
    x = input_tensor('x', (33, 7))
    a, b, c = input_tensor('a', (7, 9)), input_tensor('b', (9, 11)), input_tensor('c', (11, 3))
    d = input_tensor('d', (3, 6))
    first, second = x @ a, (x @ a) @ b
    third = second @ c
    if kind == 'chain':
        return Kernel('storage_chain', third @ d)
    if kind == 'fanout':
        return Kernel('storage_fanout', (third @ d, first @ input_tensor('e', (9, 4))))
    if kind == 'branches':
        other = input_tensor('y', (33, 7)) @ input_tensor('f', (7, 9))
        return Kernel('storage_branches', (third @ d, (other @ b) @ c))
    raise ValueError(kind)


def reference(kind, values):
    v = {name: a.astype('f8') for name, a in values.items()}
    first = v['x'] @ v['a']
    result = ((first @ v['b']) @ v['c']) @ v['d']
    if kind == 'chain':
        return (result,)
    if kind == 'fanout':
        return result, first @ v['e']
    return result, ((v['y'] @ v['f']) @ v['b']) @ v['c']


def ancestors(graph):
    result = [set() for _ in range(graph.count)]
    for level in graph.stages:
        for node in level:
            for edge in graph.edges:
                if edge.target == node:
                    result[node].update(result[edge.source] | {edge.source})
    return result


class CompositionStorageTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.CompositionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture

    def test_chain_reduces_storage_without_changing_stage_code(self):
        plan = self.fixture.plan(expression('chain'))
        baseline = DisjointPlan(**vars(plan))
        self.assertLess(plan.intermediate_layout[1], baseline.intermediate_layout[1])
        self.assertEqual(plan.estimate, baseline.estimate)
        self.assertEqual(plan.stages, baseline.stages)
        ids = plan.intermediate_ids
        offsets = dict(zip(ids, plan.intermediate_layout[0]))
        self.assertEqual(offsets[ids[0]], offsets[ids[2]])
        self.assertNotEqual(offsets[ids[0]], offsets[ids[1]])
        with patch.object(self.fixture.compiler, 'build_group', side_effect=AssertionError('compiled')):
            with self.assertRaisesRegex(ValueError, 'workspace'):
                plan.build(self.fixture.compiler, pool=self.fixture.pool, workspace_limit=plan.workspace_bytes-1)

    def test_fanout_and_independent_branches_preserve_partial_order(self):
        for kind in ('chain', 'fanout', 'branches'):
            plan = self.fixture.plan(expression(kind))
            baseline = DisjointPlan(**vars(plan))
            values = fixtures.samples(plan.kernel)
            before = baseline.build(self.fixture.compiler, pool=self.fixture.pool).prepare(**values)
            after = plan.build(self.fixture.compiler, pool=self.fixture.pool).prepare(**values)
            self.assertEqual(ancestors(before.graph.dependency_plan), ancestors(after.graph.dependency_plan))
            self.assertLessEqual(plan.workspace_bytes, baseline.workspace_bytes)
            for _ in range(2):
                for actual, expected in zip(after(), plan.kernel.interpret(**values)):
                    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=5e-4)
                values['x'][...] *= .5
            self.assertFalse(self.fixture.fixture.errors)

    def test_same_stage_outputs_and_consumed_operands_never_alias(self):
        a, b, c = input_tensor('a', (5, 7)), input_tensor('b', (7, 9)), input_tensor('c', (9, 3))
        value = a @ b
        plan = self.fixture.plan(Kernel('same_stage', ((value @ c) @ input_tensor('d', (3, 4)),
                                                     (value+2) @ input_tensor('e', (9, 4)))))
        ids, (offsets, _) = plan.intermediate_ids, plan.intermediate_layout
        ranges = {i: (o, o+math.prod(plan.kernel.nodes[i].shape)*4) for i, o in zip(ids, offsets)}
        for stage in plan.stages:
            live = {i for _, i in stage.inputs} | set(stage.outputs)
            live = list(live & ranges.keys())
            for pos, left in enumerate(live):
                for right in live[pos+1:]:
                    x, y = ranges[left], ranges[right]
                    self.assertTrue(x[1] <= y[0] or y[1] <= x[0])

    def test_empty_edge_does_not_order_unrelated_storage(self):
        a = input_tensor('a', (5, 7))
        first = a @ input_tensor('b', (7, 9))
        empty = first @ input_tensor('e', (9, 0))
        third = empty @ input_tensor('f', (0, 3))
        plan = self.fixture.plan(Kernel('empty_link', third @ input_tensor('g', (3, 4))))
        baseline = DisjointPlan(**vars(plan))
        values = fixtures.samples(plan.kernel)
        before = baseline.build(self.fixture.compiler, pool=self.fixture.pool).prepare(**values)
        after = plan.build(self.fixture.compiler, pool=self.fixture.pool).prepare(**values)
        self.assertEqual(ancestors(before.graph.dependency_plan), ancestors(after.graph.dependency_plan))
        np.testing.assert_array_equal(after()[0], 0)

    def test_random_dags_preserve_memory_partial_order(self):
        from aks.composition import _intermediate_layout
        from aks.graph import _plan_accesses
        rng = np.random.default_rng(8023)
        for _ in range(200):
            count = int(rng.integers(3, 16))
            nodes = tuple(input_tensor('n'+str(i), (int(rng.integers(0, 31)),),
                                       'f32' if i % 2 else 'i8') for i in range(count))
            stages = tuple(SimpleNamespace(inputs=tuple(('n'+str(j), j) for j in range(i)
                                                       if rng.random() < .25), outputs=(i,))
                           for i in range(count))
            ids = tuple(range(count-2))
            plan = SimpleNamespace(kernel=SimpleNamespace(nodes=nodes), intermediate_ids=ids, stages=stages, dependencies=())
            original = workspace_layout(math.prod(nodes[i].shape)*np.dtype(nodes[i].dtype.numpy_name).itemsize for i in ids)
            packed = _intermediate_layout(plan)
            self.assertLessEqual(packed[1], original[1])
            self.assertEqual(packed[1] % 64, 0)
            self.assertTrue(all(offset % 64 == 0 for offset in packed[0]))
            layouts = []
            for offsets, size in (original, packed):
                storage = np.empty(size, 'u1')
                values = {i: np.ndarray(nodes[i].shape, dtype=nodes[i].dtype.numpy_name, buffer=storage, offset=o)
                          for i, o in zip(ids, offsets)}
                values.update((i, np.empty(nodes[i].shape, nodes[i].dtype.numpy_name)) for i in range(count-2, count))
                calls = [SimpleNamespace(inputs=tuple(values[j] for _, j in s.inputs), outputs=(values[i],),
                                         workspace=np.empty(0, 'u1')) for i, s in enumerate(stages)]
                layouts.append(ancestors(_plan_accesses(calls)))
            self.assertEqual(*layouts)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeCompositionStorageTests(unittest.TestCase):
    def test_partial_order_reuse_and_replay(self):
        from aks import CpuTopology, Schedule
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for kind in ('chain', 'fanout', 'branches'):
                kernel = expression(kind)
                for backend in ('llvm', 'c'):
                    for threads in (1, 2):
                        schedule = Schedule(matrix_engine='sme', output_layout='strided', threads=threads,
                                            task_rows=16 if threads > 1 else 0)
                        plan = plan_composition(kernel, compiler=compiler, target=pool.target, backend=backend,
                                                workers=2, matrix_schedule=schedule)
                        baseline = DisjointPlan(**vars(plan))
                        values = {n: a[:, ::-1] for n, a in fixtures.samples(kernel).items()}
                        disjoint_call = baseline.build(compiler, pool=pool).prepare(**values)
                        executable = plan.build(compiler, pool=pool)
                        for policy in ('auto', 'ready'):
                            owners = [np.full((s.shape[0]+2, s.shape[1]+2), 12345, 'f4') for s in kernel.outputs]
                            outputs = tuple(a[1:-1, 1:-1][:, ::-1] for a in owners)
                            scratch = np.full(executable.workspace_bytes+128, 165, 'u1')
                            call = executable.prepare(**values, outputs=outputs, workspace=scratch[64:-64],
                                                      policy=policy, buffer_checks='native', dispatch='native')
                            self.assertEqual(ancestors(disjoint_call.graph.dependency_plan), ancestors(call.graph.dependency_plan))
                            for _ in range(3):
                                oracle = reference(kind, values)
                                for actual, expected in zip(call(), oracle):
                                    np.testing.assert_allclose(actual, expected, rtol=8e-4, atol=8e-4)
                                for owner in owners:
                                    for guard in (owner[0], owner[-1], owner[:, 0], owner[:, -1]):
                                        np.testing.assert_array_equal(guard, 12345)
                                np.testing.assert_array_equal(scratch[:64], 165)
                                np.testing.assert_array_equal(scratch[-64:], 165)
                                values['x'][...] *= .5
                            print('COMPOSITION_STORAGE_PASS', kind, backend, threads, policy,
                                  baseline.intermediate_layout[1], plan.intermediate_layout[1], flush=True)


if __name__ == '__main__':
    unittest.main()
