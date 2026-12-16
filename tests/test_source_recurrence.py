"""Natural row indexing preserves immutable state and general recurrence plans."""
import unittest
import os
import numpy as np
from aks import kernel, input_tensor
from aks.sve_indexed_recurrence import plan


def recurrence(initial, signal):
    state = initial
    for level in range(1, initial.shape[0]):
        state = state.updated(level, state[level - 1] * .75 + signal[level - 1] * .25)
    return state


def reverse_recurrence(initial, signal):
    state = initial
    for level in range(initial.shape[0] - 2, -1, -1):
        state = state.updated(level, state[level + 1] * .75 + signal[level] * .25)
    return state


def unknown_index(initial, index):
    return initial[index]


class SourceRecurrenceTests(unittest.TestCase):
    def test_invalid_ranges_and_types(self):
        from aks.source_indexing import induction_range
        source = input_tensor('source', (3, 7))
        index = input_tensor('index', (), 'i32')
        with induction_range(index, 3):
            source[index]
            with self.assertRaisesRegex(ValueError, 'cannot prove'):
                source[index + 1]
            with self.assertRaisesRegex(ValueError, 'cannot prove'):
                source[(index + 2147483647) - 2147483647]
            with self.assertRaises(TypeError):
                source.updated(index, input_tensor('wrong', (7,), 'f64'))
        with self.assertRaisesRegex(ValueError, 'cannot prove'):
            source[index]
        with self.assertRaises(IndexError):
            source.updated(3, 0.)

    def test_forward_reverse_empty_and_layouts(self):
        for rows in (0, 1, 2, 9):
            for width in (1, 7, 17):
                for dtype in ('f32', 'f64'):
                    initial = np.arange(rows * width, dtype='f4' if dtype == 'f32' else 'f8').reshape(rows, width)[:, ::-1]
                    signal = np.ones_like(initial)
                    for function, steps in ((recurrence, range(1, rows)), (reverse_recurrence, range(rows - 2, -1, -1))):
                        graph = kernel(function).trace(input_tensor('initial', (rows, width), dtype), input_tensor('signal', (rows, width), dtype))
                        expected = initial.copy()
                        for level in steps:
                            previous = level - 1 if function is recurrence else level + 1
                            source = level - 1 if function is recurrence else level
                            expected[level] = expected[previous] * .75 + signal[source] * .25
                        np.testing.assert_array_equal(graph.interpret(initial=initial, signal=signal)[0], expected)
                        if rows > 1 and dtype == 'f32' and function is recurrence:
                            self.assertIsNotNone(plan(graph))

    def test_unknown_index_rejected(self):
        with self.assertRaisesRegex(SyntaxError, 'cannot prove'):
            kernel(unknown_index).trace(input_tensor('initial', (3, 7)), input_tensor('index', (), 'i32'))

    def test_static_update_retains_old_value(self):
        source = input_tensor('source', (3, 7))
        from aks import Kernel
        graph = Kernel('immutable', (source.updated(-1, 2.), source))
        values = np.ones((3, 7), dtype='f4')
        result, old = graph.interpret(source=values)
        np.testing.assert_array_equal(result[-1], 2.)
        np.testing.assert_array_equal(old, values)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeSourceRecurrenceTests(unittest.TestCase):
    def test_default_jit_layouts_replay_and_guards(self):
        from aks import jit
        for backend in ('c', 'llvm'):
            for dtype in ('f4', 'f8'):
                for function in (recurrence, reverse_recurrence):
                    with jit(function, backend=backend) as compiled:
                        initial = np.arange(9 * 17, dtype=dtype).reshape(9, 17)[:, ::-1]
                        signal = np.ones_like(initial)
                        original = initial.copy()
                        with compiled.prepare(initial, signal) as call:
                            for _ in range(2):
                                expected = initial.copy()
                                steps = range(1,9) if function is recurrence else range(7,-1,-1)
                                for level in steps:
                                    previous = level-1 if function is recurrence else level+1
                                    source = level-1 if function is recurrence else level
                                    expected[level] = expected[previous]*.75 + signal[source]*.25
                                np.testing.assert_array_equal(call(), expected)
                                np.testing.assert_array_equal(initial, original)
                                signal += 1


if __name__ == '__main__':
    unittest.main()
