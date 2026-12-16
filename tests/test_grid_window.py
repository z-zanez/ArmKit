"""Bounded active-program storage, ready scheduling and native failure semantics."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from _test_compat import enter_context

from aks.grid_launch import _GridPointer, _GridStage, _NativeGrid
from aks.pool import NativePool, _Task, _Result
from aks.runtime import Compiler


FUNCTION = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)


def make_grid(pool, shape, actions, parents):
    callbacks, stages, owners, errors = [], [], [], []
    for action, dependencies in zip(actions, parents):
        def invoke(inputs, outputs, strides, workspace, action=action):
            try:
                position = tuple(ctypes.cast(inputs[i], ctypes.POINTER(ctypes.c_int32))[0]
                                 for i in range(len(shape)))
                return action(position)
            except BaseException as error:
                errors.append(error)
                return 97
        callback = FUNCTION(invoke)
        callbacks.append(callback)
        pointers = (ctypes.c_void_p * len(shape))()
        steps = (_GridPointer * len(shape))(*(_GridPointer(0, axis) for axis in range(len(shape))))
        edges = (ctypes.c_uint64 * len(dependencies))(*dependencies)
        owners.extend((pointers, steps, edges))
        stages.append(_GridStage(_Task(ctypes.cast(callback, ctypes.c_void_p), pointers, None, None, None),
            steps, len(shape), None, 0, 0, edges, len(edges)))
    descriptors = (_GridStage * len(stages))(*stages)
    with pool._borrow():
        graph = _NativeGrid(pool, descriptors, shape)
    graph._callbacks, graph._errors = callbacks, errors
    # All descriptors/coordinate selectors/dependency arrays may be discarded.
    for stage in descriptors:
        stage.task.function = None
        stage.dependencies = None
    return graph


def run_grid(pool, graph):
    result = _Result()
    with pool._borrow():
        status = pool._handle.aks_pool_run_graph(pool._pointer, graph._pointer, ctypes.byref(result))
    if graph._errors: raise graph._errors[0]
    return status, result


def bounded_probe():
    """Run only inside a scheduled subprocess with a constrained address space."""
    import resource
    with NativePool(4, compiler=Compiler()) as pool:
        # Warm thread-local and callback state before restricting allocations.
        small = make_grid(pool, (8,), (lambda _: 73,), ((),))
        assert run_grid(pool, small)[0] == 3
        page_size = os.sysconf('SC_PAGE_SIZE')
        current = int(Path('/proc/self/statm').read_text().split()[0]) * page_size
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        ceiling = current + 32 * 1024 * 1024
        if hard != resource.RLIM_INFINITY: ceiling = min(ceiling, hard)
        if soft != resource.RLIM_INFINITY: ceiling = min(ceiling, soft)
        assert ceiling - current >= 8 * 1024 * 1024, 'insufficient probe headroom'
        resource.setrlimit(resource.RLIMIT_AS, (ceiling, hard))
        large = make_grid(pool, (2**31 - 1,), (lambda _: 73,), ((),))
        for _ in range(2):
            status, result = run_grid(pool, large)
            assert status == 3 and result.task_status == 73 and result.failed_task < 4
            assert result.completed == 0
        final = int(Path('/proc/self/statm').read_text().split()[0]) * page_size
        print('COMPACT_GRID_BOUNDED_PASS', dict(programs=2**31 - 1, headroom=ceiling-current,
                                              virtual_bytes_delta=final-current), flush=True)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native grid runtime')
class NativeGridWindowTests(unittest.TestCase):
    def setUp(self):
        self.compiler = Compiler()
        self.pool = enter_context(self, NativePool(4, compiler=self.compiler))
        self.assertTrue(hasattr(self.pool._handle, 'aks_grid_create'))

    def test_recycled_three_axis_slots_dependencies_and_pool_resize(self):
        parents = ((), (0,), (), (1, 2))
        seen = {}
        def stage(index):
            def action(position):
                completed = seen.setdefault(position, set())
                self.assertTrue(set(parents[index]) <= completed)
                self.assertNotIn(index, completed)
                completed.add(index)
                return 0
            return action
        graph = make_grid(self.pool, (5, 3, 7), tuple(stage(i) for i in range(4)), parents)
        with NativePool(1, compiler=self.compiler) as single:
            for pool in (self.pool, self.pool, single, self.pool):
                seen.clear()
                status, result = run_grid(pool, graph)
                self.assertEqual((status, result.completed), (0, 420))
                self.assertEqual(len(seen), 105)
                self.assertTrue(all(s == {0, 1, 2, 3} for s in seen.values()))

    def test_independent_stages_remain_ready_scheduled(self):
        entered, child = threading.Event(), threading.Event()
        def slow(_):
            entered.set()
            return 0 if child.wait(5) else 81
        def finish(_):
            if not entered.wait(5): return 82
            child.set()
            return 0
        graph = make_grid(self.pool, (1,), (lambda _: 0, slow, finish), ((), (), (0,)))
        for _ in range(3):
            entered.clear()
            child.clear()
            status, result = run_grid(self.pool, graph)
            self.assertEqual((status, result.completed), (0, 3))

    def test_unblocked_slots_advance_without_program_wave_barrier(self):
        later_done = threading.Event()
        def first(position):
            return 0 if position[0] or later_done.wait(5) else 83
        def last(position):
            if position == (4,): later_done.set()
            return 0
        graph = make_grid(self.pool, (37,), (first, lambda _: 0, last), ((), (0,), (1,)))
        status, result = run_grid(self.pool, graph)
        self.assertEqual((status, result.completed), (0, 111))
        self.assertTrue(later_done.is_set())

    def test_failure_reports_logical_index_and_replay_recovers(self):
        state, tails = {'fail': True}, set()
        def middle(position):
            return 73 if state['fail'] and position == (11,) else 0
        def last(position):
            tails.add(position[0])
            return 0
        graph = make_grid(self.pool, (64,), (lambda _: 0, middle, last), ((), (0,), (1,)))
        status, result = run_grid(self.pool, graph)
        self.assertEqual((status, result.failed_task, result.task_status), (3, 34, 73))
        self.assertNotIn(11, tails)
        state['fail'] = False
        tails.clear()
        status, result = run_grid(self.pool, graph)
        self.assertEqual((status, result.completed), (0, 192))
        self.assertEqual(tails, set(range(64)))

    def test_cancellation_drains_running_stages_without_recycling(self):
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        tails = []
        def first(_):
            entered.set()
            return 0 if release.wait(5) else 84
        def last(position):
            tails.append(position[0])
            return 0
        graph = make_grid(self.pool, (31,), (first, last), ((), (0,)))
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(run_grid, self.pool, graph)
            try:
                self.assertTrue(entered.wait(3))
                self.assertTrue(self.pool.cancel())
                self.assertFalse(future.done())
            finally:
                release.set()
            status, result = future.result(5)
        self.assertEqual(status, 4)
        self.assertGreaterEqual(result.completed, 1)
        self.assertLessEqual(result.completed, 4)
        self.assertEqual(tails, [])
        status, result = run_grid(self.pool, graph)
        self.assertEqual((status, result.completed), (0, 62))
        self.assertEqual(set(tails), set(range(31)))

    def test_shared_graph_serializes_across_pools_and_empty_grid(self):
        seen = [0] * 127
        def count(position):
            seen[position[0]] += 1
            return 0
        graph = make_grid(self.pool, (127,), (count,), ((),))
        with NativePool(2, compiler=self.compiler) as other, ThreadPoolExecutor(2) as executor:
            futures = [executor.submit(run_grid, pool, graph) for pool in (self.pool, other)]
            for future in futures:
                status, result = future.result(10)
                self.assertEqual((status, result.completed), (0, 127))
        self.assertEqual(seen, [2] * 127)
        empty = make_grid(self.pool, (3, 0, 7), (lambda _: 99,), ((),))
        status, result = run_grid(self.pool, empty)
        self.assertEqual((status, result.completed), (0, 0))

    def test_billion_program_grid_under_bounded_address_space(self):
        result = subprocess.run([sys.executable, '-c', 'from test_grid_window import bounded_probe; bounded_probe()'],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('COMPACT_GRID_BOUNDED_PASS', result.stdout)
        print(result.stdout.strip(), flush=True)


if __name__ == '__main__': unittest.main()
