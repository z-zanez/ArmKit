"""Structural coverage for bounded final partitions, without shape tables."""
import unittest
import numpy as np
from aks import Kernel, Schedule, input_tensor
from aks.caller_participant import _uniform
from aks.partition import partition, _window_sum


def reduction(size, *, dtype='f32', order='reassociated', scale=.5):
    x = input_tensor('x', (size,), dtype)
    return Kernel('partial', (x * scale).abs().sum(order=order))


class RaggedParticipationTests(unittest.TestCase):
    def test_participation_scope(self):
        for workers in (2, 3, 4, 8, 16, 32, 36):
            for width in (64, 1024, 32768):
                full = reduction(width)
                for tail in (width - 1, width * 15 // 16):
                    self.assertTrue(_uniform([full] * (workers - 1) + [reduction(tail)], workers))
                for tail in (width * 15 // 16 - 1, width + 1):
                    self.assertFalse(_uniform([full] * (workers - 1) + [reduction(tail)], workers))
                for other in (reduction(width - 1, dtype='f64'), reduction(width - 1, order='ordered'),
                              reduction(width - 1, scale=.25)):
                    self.assertFalse(_uniform([full] * (workers - 1) + [other], workers))
                self.assertFalse(_uniform([reduction(width - 1)] + [full] * (workers - 1), workers))
                self.assertFalse(_uniform([full] * (2 * workers - 1) + [reduction(width - 1)], workers))

    def test_partition_boundaries_and_views(self):
        for workers in (2, 4, 32):
            for width in (16, 64, 127):
                for tail in (1, width - 1, width):
                    size = width * (workers - 1) + tail
                    x = input_tensor('x', (size,))
                    value = (x * .5).abs().window(0, width, stride=width, padding=(0, width-tail)).sum(1, order='reassociated')
                    kernel = Kernel('partials', value)
                    plan = partition(kernel, Schedule(threads=workers, task_rows=1, task_policy='static'))
                    self.assertEqual(len(plan.tasks), workers)
                    for stride in (1, -1, 3):
                        array = np.arange(size * abs(stride), dtype='f4')[::stride][:size]
                        values = []
                        for index, task in enumerate(plan.tasks):
                            self.assertEqual(task.kernel.inputs[0].shape, (width if index < workers - 1 else tail,))
                            self.assertFalse(any(n.op == 'window' for n in task.kernel.nodes))
                            bound = task.bind(dict(x=array))
                            self.assertTrue(all(np.shares_memory(v, array) for v in bound.values()))
                            values.append(task.kernel.interpret(**bound)[0])
                        np.testing.assert_allclose(np.concatenate(values), kernel.interpret(x=array)[0], rtol=3e-6)

    def test_unsupported_windows_remain_rejected(self):
        x = input_tensor('x', (129,))
        for window in (x.window(0, 64, stride=32), x.window(0, 64, stride=64, padding=(1, 0)),
                       x.window(0, 64, stride=64, dilation=2)):
            self.assertFalse(_window_sum(window.sum(1, order='reassociated')))
        window = x.window(0, 64, stride=64, padding=(0, 63))
        self.assertFalse(_window_sum(window.sum(1)))
        self.assertFalse(_window_sum(window.sum(1, keepdims=True, order='reassociated')))
        with self.assertRaises(NotImplementedError):
            partition(Kernel('multiple', window.sum(1, order='reassociated')),
                      Schedule(threads=2, task_rows=2))


if __name__ == '__main__':
    unittest.main()
