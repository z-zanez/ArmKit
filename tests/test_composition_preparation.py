"""Metadata-only DAG packing plans against real composition buffer binding."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.composition_preparation import _inspect_composition_preparations, _inspect_composition_bindings
from test_auto_schedule import TARGET
import test_composition
from test_composition_storage import expression


class CompositionPreparationTests(unittest.TestCase):
    def setUp(self):
        fixture = test_composition.CompositionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.compiler, self.pool = fixture, fixture.compiler, fixture.pool
        self.pool.compiler = self.compiler

    def compare(self, kernel, *, values=None, outputs=None, **options):
        plan = self.fixture.plan(kernel, **options)
        values = test_composition.samples(kernel) if values is None else values
        with patch('numpy.empty', side_effect=AssertionError('preflight allocated tensors')), \
                patch('subprocess.run', side_effect=AssertionError('preflight compiled')):
            preflight = _inspect_composition_preparations(plan, values, outputs=outputs)
        programs = {i: program for i, (program, _) in preflight.programs}
        with patch('aks.arm_pipeline.planned_arm_program', side_effect=AssertionError('rebind lowered IR')), \
                patch('aks.compilation_reuse.arm_program', side_effect=AssertionError('rebind lowered IR')):
            rebound = _inspect_composition_bindings(plan, values, outputs, programs)
        self.assertEqual(rebound.to_dict(), preflight.to_dict())
        compiled = plan.build(self.compiler, pool=self.pool)
        for stage, child in zip(plan.stages, compiled.executable.children):
            if stage.schedule.threads != 1: continue
            _, _, metadata = self.compiler._source(stage.kernel, plan.backend, stage.schedule, TARGET)
            child.metadata = dict(metadata=metadata)
        actual = compiled.prepare(**values, outputs=outputs).graph.inspect_preparations()
        preflight.verify(actual)
        self.assertEqual(preflight.workspace_bytes, max(plan.workspace_bytes,
            preflight.packing_offset+actual.workspace_bytes))
        self.assertGreaterEqual(preflight.packing_offset, plan.intermediate_layout[1])
        self.assertLessEqual(preflight.retained_workspace_bytes, plan.workspace_bytes)
        for index, (member, offset) in enumerate(zip(plan.estimate.members, plan.estimate.workspace_offsets)):
            if preflight.layout.private_offsets[index] is None and member.workspace_bytes:
                self.assertGreaterEqual(preflight.packing_offset,
                    plan.intermediate_layout[1]+offset+member.workspace_bytes)
        with self.assertRaisesRegex(ValueError, 'differs'):
            replace(preflight, layout=replace(preflight.layout, workspace_bytes=preflight.layout.workspace_bytes+64)).verify(actual)
        return preflight

    def test_shared_scratch_replaces_dead_original_capacity(self):
        x = input_tensor('x', (17, 19))
        a, b = input_tensor('a', (19, 33)), input_tensor('b', (19, 35))
        for backend in ('llvm', 'c'):
            preflight = self.compare(Kernel('shared_capacity', (x @ a, x @ b)), backend=backend)
            self.assertEqual(preflight.retained_workspace_bytes, 0)
            self.assertEqual(preflight.workspace_bytes, preflight.original_workspace_bytes)
            old_capacity = (preflight.original_workspace_bytes+63)//64*64+preflight.layout.workspace_bytes
            self.assertLess(preflight.workspace_bytes, old_capacity)

    def test_unselected_scratch_is_retained_in_any_stage_order(self):
        x, y = input_tensor('x', (17, 19)), input_tensor('y', (17, 19))
        a, b, c = (input_tensor(name, (19, n)) for name, n in (('a', 33), ('b', 35), ('c', 37)))
        for outputs in ((x @ a, x @ b, y @ c), (y @ c, x @ a, x @ b)):
            for backend in ('llvm', 'c'):
                preflight = self.compare(Kernel('mixed_capacity', outputs), backend=backend)
                self.assertGreater(preflight.retained_workspace_bytes, 0)
                self.assertGreater(preflight.saved_preparation_executions, 0)

    def test_external_and_intermediate_fanout_both_backends(self):
        x = input_tensor('x', (5, 7))
        a, b = input_tensor('a', (7, 9)), input_tensor('b', (7, 11))
        first = x @ a
        kernels = (Kernel('external', (x @ a, x @ b)),
                   Kernel('internal', (first @ input_tensor('c', (9, 4)),
                                       first @ input_tensor('d', (9, 6)))))
        for backend in ('llvm', 'c'):
            for kernel in kernels:
                self.assertGreater(self.compare(kernel, backend=backend).saved_preparation_executions, 0)

    def test_reused_intermediates_and_managed_stages(self):
        for backend in ('llvm', 'c'):
            for kind in ('chain', 'fanout', 'branches'):
                for threads in (1, 2):
                    self.compare(expression(kind), backend=backend, matrix_schedule=Schedule(
                        matrix_engine='sme', threads=threads, task_rows=16 if threads > 1 else 0,
                        output_layout='strided'))

    def test_external_exact_aliases_strides_and_duplicate_roots(self):
        x, y = input_tensor('x', (5, 7)), input_tensor('y', (5, 7))
        a, b = input_tensor('a', (7, 3)), input_tensor('b', (7, 4))
        left = x @ a
        kernel = Kernel('aliased', (left, y @ b, left))
        values = test_composition.samples(kernel)
        values['x'] = values['x'][:, ::-1]
        values['y'] = values['x'].view()
        out = np.empty((5, 6), 'f4')[:, ::-2]
        outputs = (out, np.empty((5, 8), 'f4')[:, ::2], out)
        self.assertGreater(self.compare(kernel, values=values, outputs=outputs).saved_preparation_executions, 0)

    def test_empty_and_output_overlap_rejection(self):
        x = input_tensor('x', (0, 7))
        kernel = Kernel('empty', (x @ input_tensor('a', (7, 3)), x @ input_tensor('b', (7, 4))))
        self.compare(kernel)
        x = input_tensor('x', (3, 3))
        kernel = Kernel('bad_alias', (x @ x, (x @ x)+1))
        plan = self.fixture.plan(kernel)
        values = dict(x=np.ones((3, 3), 'f4'))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            _inspect_composition_preparations(plan, values, outputs=(values['x'], values['x']))


if __name__ == '__main__':
    unittest.main()
