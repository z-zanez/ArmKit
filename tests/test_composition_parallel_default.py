"""Implicit composite schedules reuse independent-output parallel policies."""
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor, nn, plan_composition
from aks.auto_schedule import _default_parallel_schedule
from aks.composition_schedule import independent_reduction_schedule
from aks.partition import partition
from test_auto_schedule import TARGET, offline_compiler


class CompositionParallelDefaultTests(unittest.TestCase):
    def test_composition_parallelizes_matrix_and_reduction_stages(self):
        q = input_tensor('q', (2, 257, 65))
        k = input_tensor('k', (2, 65, 257))
        v = input_tensor('v', (2, 257, 65))
        graph = Kernel('composed', nn.softmax(q @ k) @ v)
        for backend in ('c', 'llvm'):
            plan = plan_composition(graph, compiler=offline_compiler(), target=TARGET,
                                    workers=4, backend=backend)
            self.assertEqual([s.schedule.threads for s in plan.stages], [4, 4, 4])
            self.assertTrue(all(m.task_count >= 4 for m in plan.estimate.members))
            self.assertTrue(all(s.schedule.math_mode == 'strict' for s in plan.stages))

    def test_explicit_schedules_are_not_replaced(self):
        x = input_tensor('x', (257, 257))
        w = input_tensor('w', (257, 257))
        graph = Kernel('explicit', nn.softmax(x @ w))
        matrix = Schedule(matrix_engine='sme', output_layout='strided')
        vector = Schedule(matrix_engine='sve', output_layout='strided')
        plan = plan_composition(graph, compiler=offline_compiler(), target=TARGET,
            workers=4, matrix_schedule=matrix, vector_schedule=vector)
        for stage in plan.stages:
            self.assertEqual(stage.schedule, matrix if stage.schedule.matrix_engine == 'sme' else vector)

    def test_reductions_keep_full_axes_and_order(self):
        compiler = offline_compiler()
        base = Schedule(matrix_engine='sve', tile=(1, 32, 1), workspace_reuse=True)
        x = input_tensor('x', (2, 257, 257))
        for output in (nn.softmax(x), nn.layer_norm(x)[0], nn.rms_norm(x)[0]):
            graph = Kernel('rows', output)
            for backend in ('c', 'llvm'):
                with patch('subprocess.run', side_effect=AssertionError('unexpected profiling')):
                    selected = _default_parallel_schedule(graph, base, compiler=compiler,
                        target=TARGET, backend=backend, workers=4)
                self.assertEqual(selected.threads, 4)
                self.assertEqual(selected.task_shape[-1], 0)
                for task in partition(graph, selected).tasks:
                    for node in task.kernel.nodes:
                        if node.op == 'sum':
                            self.assertEqual(dict(node.attrs).get('order', 'ordered'), 'ordered')
                            self.assertEqual(node.args[0].shape[node.attr('axis')], 257)

    def test_small_scalar_and_unsplittable_reductions_stay_serial(self):
        base = Schedule(matrix_engine='sve')
        for output in (nn.softmax(input_tensor('x', (8, 17))),
                       nn.softmax(input_tensor('x', (65536,))),
                       input_tensor('x', (65536,)).sum()):
            graph = Kernel('serial', output)
            selected = independent_reduction_schedule(graph, base, compiler=offline_compiler(),
                target=TARGET, backend='llvm', workers=4)
            self.assertEqual(selected, base)

    def test_wide_budget_can_select_a_smaller_independent_team(self):
        graph = Kernel('rows', nn.softmax(input_tensor('x', (137, 997))))
        selected = independent_reduction_schedule(graph, Schedule(matrix_engine='sve', tile=(1, 16, 1)),
            compiler=offline_compiler(), target=TARGET, backend='llvm', workers=32)
        self.assertGreater(selected.threads, 1)
        self.assertLess(selected.threads, 32)
        self.assertEqual(selected.task_shape[-1], 0)
        small = Kernel('small', nn.softmax(input_tensor('x', (65, 1025))))
        serial = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        self.assertEqual(independent_reduction_schedule(small, serial,
            compiler=offline_compiler(), target=TARGET, backend='llvm', workers=32), serial)

    def test_explicit_source_grid_keeps_serial_stages(self):
        from aks.jit import _plan_source
        x = input_tensor('x', (512, 256))
        w = input_tensor('w', (256, 512))
        v = input_tensor('v', (512, 256))
        graph = Kernel('grid_body', (x @ w).relu() @ v)
        _, plan = _plan_source(graph, offline_compiler(), TARGET, 'llvm', None,
                               workers=32, task_grid=True)
        self.assertIsNotNone(plan)
        self.assertTrue(all(stage.schedule.threads == 1 for stage in plan.stages))

    def test_known_lowering_failure_falls_back_but_bugs_surface(self):
        graph = Kernel('rows', nn.softmax(input_tensor('x', (257, 257))))
        base = Schedule(matrix_engine='sve')
        compiler = offline_compiler()
        options = dict(compiler=compiler, target=TARGET, backend='llvm', workers=4)
        with patch.object(compiler, 'inspect', side_effect=NotImplementedError('unsupported')):
            self.assertEqual(independent_reduction_schedule(graph, base, **options), base)
        with patch.object(compiler, 'inspect', side_effect=RuntimeError('defect')):
            with self.assertRaisesRegex(RuntimeError, 'defect'):
                independent_reduction_schedule(graph, base, **options)


if __name__ == '__main__':
    unittest.main()
