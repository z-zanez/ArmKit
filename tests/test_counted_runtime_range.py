"""Bounded runtime ranges preserve induction, effects and shared-read eligibility."""
import unittest
import os
import numpy as np

from aks import Kernel, input_tensor, kernel, load_block, program_id, store_block
from aks.frontend_loops import counted_runtime_range
from aks.grid_context import grid_scope
from aks.grid_shared_packing import plan
from aks.source_memory import buffer_input


def recurrence(x, stop, start=1, step=1):
    state = x
    for i in range(start, stop, step):
        state = state + i
    return state


def controlled(x, stop):
    state = x
    for i in range(1, stop, 2):
        if i == 3:
            continue
        if i > 7:
            break
        state = state + i
    return state


def empty_range(stop):
    for i in range(1, stop):
        pass
    return stop


def shared_recurrence(x, weights, output):
    row = program_id(0) * 16
    state = load_block(x, (row, 0), (16, 16))
    for block in range(1, weights.extent(0) // 16):
        matrix = load_block(weights, (block * 16, 0), (16, 16))
        state = state @ matrix
    store_block(output, (row, 0), state)


def peeled_shared_recurrence(x, weights, output, escape=False):
    row = program_id(0) * 16
    state = load_block(x, (row, 0), (16, 16))
    matrix = load_block(weights, (0, 0), (16, 16))
    state = state @ matrix
    for block in range(1, weights.extent(0) // 16):
        matrix = load_block(weights, (block * 16, 0), (16, 16))
        state = state @ matrix
    store_block(output, (row, 0), state)
    if escape:
        store_block(output, (row, 0), matrix)


class CountedRuntimeRangeTests(unittest.TestCase):
    def test_count_bounds_do_not_wrap(self):
        stop = input_tensor('stop', (), 'i32')
        limits = (-2147483648, -1, 0, 1, 7, 2147483646, 2147483647)
        for start in (0, 1, 17, 2147483646, 2147483647):
            for step in (1, 2, 3, 2147483647):
                _, count, _ = counted_runtime_range(start, stop, step)
                graph = Kernel('range_count', count)
                for end in limits:
                    with self.subTest(start=start, step=step, end=end):
                        actual, = graph.interpret(stop=np.array(end, 'i4'))
                        self.assertEqual(int(actual), len(range(start, end, step)))

    def test_induction_and_control_flow(self):
        x, stop = input_tensor('x', (3,), 'i32'), input_tensor('stop', (), 'i32')
        values = np.array([1, -2, 7], 'i4')
        for start, step in ((0, 1), (1, 1), (4, 3), (2147483645, 2)):
            graph = kernel(recurrence).trace(x, stop, start, step)
            self.assertTrue(any(n.op == 'loop_result' for n in graph.nodes))
            self.assertFalse(any(n.op == 'while_result' for n in graph.nodes))
            ends = (-2147483648, 0, 1, 4, 11) if start < 100 else (2147483646, 2147483647)
            for end in ends:
                expected = values.copy()
                with np.errstate(over='ignore'):
                    for i in range(start, end, step): expected += np.int32(i)
                actual, = graph.interpret(x=values, stop=np.array(end, 'i4'))
                np.testing.assert_array_equal(actual, expected)
        graph = kernel(controlled).trace(x, stop)
        for end in (-2, 1, 4, 7, 20):
            expected = values.copy()
            for i in range(1, end, 2):
                if i == 3: continue
                if i > 7: break
                expected += i
            actual, = graph.interpret(x=values, stop=np.array(end, 'i4'))
            np.testing.assert_array_equal(actual, expected)

    def test_unproved_ranges_keep_existing_path(self):
        stop = input_tensor('stop', (), 'i32')
        for start, step in ((-1, 1), (1, -1), (1, 0), (1, stop), (stop, 1)):
            self.assertIsNone(counted_runtime_range(start, stop, step))
        graph = kernel(empty_range).trace(stop)
        actual, = graph.interpret(stop=np.array(5, 'i4'))
        self.assertEqual(int(actual), 5)

    def test_offset_loop_retains_shared_packing_proof(self):
        with grid_scope((4,)):
            graph = kernel(shared_recurrence).trace(
                buffer_input('x', (64, 16)), buffer_input('weights', (128, 16)),
                buffer_input('output', (64, 16)))
        notes = []
        records = plan(graph, (4,), diagnostics=notes, floating=True)
        self.assertEqual(notes, [])
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0].iteration)
        self.assertEqual(records[0].trips, 7)

    def test_dead_carried_read_does_not_escape_but_observed_read_does(self):
        for escape in (False, True):
            with grid_scope((4,)):
                graph = kernel(peeled_shared_recurrence).trace(
                    buffer_input('x', (64, 16)), buffer_input('weights', (128, 16)),
                    buffer_input('output', (64, 16)), escape)
            records = plan(graph, (4,), floating=True)
            self.assertEqual(len(records), 0 if escape else 1)
            if not escape:
                from aks.grid_shared_packing import _consumer
                from test_auto_schedule import TARGET
                from test_region_sme_packed import schedule_for
                program, shared_bytes, *_ = _consumer(graph, schedule_for('f32'), TARGET, (4,), records)
                self.assertGreater(shared_bytes, 0)
                self.assertTrue(program.body)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled Arm execution required')
class NativeCountedRuntimeRangeTests(unittest.TestCase):
    def test_both_backends_with_changing_bounds_and_control(self):
        from aks import Schedule, jit
        for backend in ('c', 'llvm'):
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                for function, options in ((recurrence, {'start': 1, 'step': 3}), (controlled, {})):
                    values, stop = np.array([1, -2, 7], 'i4'), np.array(0, 'i4')
                    with jit(function, backend=backend, schedule=schedule) as compiled:
                        with compiled.prepare(values, stop, **options) as call:
                            for end in (-2147483648, -1, 0, 1, 2, 4, 11, 20):
                                stop[...] = end
                                expected = function(values.copy(), end, **options)
                                np.testing.assert_array_equal(call(), expected)


if __name__ == '__main__':
    unittest.main()
