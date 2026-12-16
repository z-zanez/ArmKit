"""Read-heavy sums admit small teams without changing ordered/explicit plans."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.jit import _plan_source
from aks.parallel_reduction import _read_streams
from test_auto_schedule import TARGET, offline_compiler


class ReadVolumeTests(unittest.TestCase):
    def test_distinct_views_and_broadcasts(self):
        x, y = input_tensor('x', (257,)), input_tensor('y', (257,))
        scalar = input_tensor('scalar', ())
        for source, count in ((x*x, 1), (x*y, 2), (x*.25, 1),
                              (x*scalar, 1), (x*x[::-1], 2)):
            self.assertEqual(_read_streams(source), count)

    def test_work_floor_across_vector_widths_and_budgets(self):
        compiler = offline_compiler()
        for bits in (128, 256, 512, 2048):
            target = replace(TARGET, sve_bits=bits)
            for workers in (3, 8, 16, 31, 32, 48, 64):
                for distinct in (False, True):
                    streams = 2 if distinct and workers >= 32 else 1
                    threshold = max(65536, (2048*(bits//32)*workers+streams-1)//streams)
                    for size in (threshold-1, threshold, threshold+17):
                        x = input_tensor('x', (size,))
                        y = input_tensor('y', (size,)) if distinct else x
                        kernel = Kernel('read_volume', (x*y).sum(order='reassociated'))
                        for backend in ('llvm', 'c'):
                            with patch('subprocess.run', side_effect=AssertionError('planner executed')):
                                _, plan = _plan_source(kernel, compiler, target, backend, None, workers=workers)
                            small = (workers >= 32 and size >= max(65536, 2048*(bits//32)*8)
                                     and size*(2 if distinct else 1) >= 32768*(bits//32))
                            self.assertEqual(plan is not None, size >= threshold or small)
                            if plan is not None:
                                self.assertEqual(plan.stages[0].schedule.threads,
                                                 workers if size >= threshold else 8)
                                self.assertEqual(plan.stages[-1].schedule.math_mode, 'strict')

    def test_strict_ordered_and_single_stream_thresholds(self):
        compiler = offline_compiler()
        for size in (524288, 786449, 1048576):
            x, y = input_tensor('x', (size,)), input_tensor('y', (size,))
            strict = Schedule(matrix_engine='sve', tile=(1, 64, 1))
            graphs = ((x*y).sum(), x.sum(order='reassociated'),
                      (x*x).sum(order='reassociated'), (x*y).sum(order='reassociated'))
            for index, output in enumerate(graphs):
                explicit = strict if index == 3 else None
                _, plan = _plan_source(Kernel('unchanged', output), compiler, TARGET,
                                       'llvm', explicit, workers=32)
                self.assertEqual(plan is not None, index in (1, 2))

    def test_medium_read_floor_and_tail_geometry(self):
        compiler = offline_compiler()
        for bits in (128, 256, 512, 2048):
            target = replace(TARGET, sve_bits=bits)
            lanes = bits // 32
            for streams in (1, 2, 3):
                floor = max(65536, 2048*lanes*8, (32768*lanes+streams-1)//streams)
                for size in (floor-1, floor, floor+17):
                    values = [input_tensor('x'+str(i), (size,)) for i in range(streams)]
                    source = values[0]
                    for value in values[1:]:
                        source = source*value
                    for backend in ('c', 'llvm'):
                        kernel = Kernel('medium_reads', source.sum(order='reassociated'))
                        _, plan = _plan_source(kernel, compiler, target, backend, None, workers=32)
                        self.assertEqual(plan is not None, size >= floor)
                        if plan is not None:
                            self.assertEqual(plan.stages[0].schedule.threads, 8)
                            chunk = size // 8 // lanes * lanes
                            self.assertEqual(plan.stages[0].kernel.outputs[0].shape, (8,))
                            self.assertEqual(len(plan.stages), 2 if chunk*8 == size else 3)
                            self.assertTrue(all(s.schedule.threads == 1 for s in plan.stages[1:]))
                            self.assertEqual(plan.stages[-1].schedule.math_mode, 'strict')


if __name__ == '__main__':
    unittest.main()
