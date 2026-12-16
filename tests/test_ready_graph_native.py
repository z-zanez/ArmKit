"""Ready scheduling, draining and ABI validation on allocated compute nodes."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path
import subprocess
import threading
from types import SimpleNamespace
import unittest

import numpy as np

from aks.pool import NativePool, PoolError, _GraphNode, _Result, _Task
from aks.runtime import Compiler, PreparedCall


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeReadyGraphTests(unittest.TestCase):
    def setUp(self):
        self.pool = NativePool(2, compiler=Compiler())
        self.addCleanup(self.pool.close)
        self.prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)

    def call(self, action):
        callback = self.prototype(lambda *_: action())
        executable = SimpleNamespace(_call=callback, _check_target=lambda *_: None)
        return PreparedCall(executable, (), (), np.empty(0, 'u1'))

    def test_native_dependency_visibility_without_python_synchronization(self):
        self.native_probe('ready_graph_probe', 'READY_GRAPH_PROBE_PASS')

    def test_native_group_continuations_without_python_synchronization(self):
        self.native_probe('graph_continuation_probe', 'GRAPH_CONTINUATION_PROBE_PASS')

    @unittest.skipUnless(os.environ.get('AKS_READY_HANDOFF_CANDIDATE') == '1',
                         'rejected handoff prototype only')
    def test_bounded_handoff_order_failure_cancel_and_trace(self):
        with NativePool(1, compiler=Compiler()) as pool:
            for mode in ('ctypes', 'native'):
                seen, state = [], dict(fail=False, cancel=False)
                def work(index):
                    seen.append(index)
                    if index == 3:
                        if state['fail']: return 89
                        if state['cancel']: return 0 if pool.cancel() else 90
                    return 0
                calls = tuple(self.call(lambda i=i: work(i)) for i in range(6))
                plan = pool.prepare_graph(calls, policy='ready', dispatch=mode,
                    dependencies=((0, 3), (3, 4), (4, 5), (1, 5), (2, 5)))
                for outcome in ('normal', 'fail', 'normal', 'cancel', 'normal'):
                    seen.clear()
                    state.update(fail=outcome == 'fail', cancel=outcome == 'cancel')
                    with pool.trace() as capture:
                        if outcome == 'normal': plan()
                        else:
                            with self.assertRaises(PoolError) as error: plan()
                            self.assertEqual(error.exception.completed, 1 if state['fail'] else 2)
                            if state['fail']:
                                self.assertEqual((error.exception.failed_task, error.exception.task_status), (3, 89))
                            else: self.assertEqual(error.exception.status, 4)
                    expected = [0, 3, 1, 2, 4, 5] if outcome == 'normal' else [0, 3]
                    self.assertEqual(seen, expected)
                    self.assertEqual([r['task'] for r in capture.records], expected)

    @unittest.skipUnless(os.environ.get('AKS_READY_HANDOFF_CANDIDATE') == '1',
                         'rejected handoff prototype only')
    def test_handoff_through_empty_group_reserves_only_one_target_task(self):
        with NativePool(1, compiler=Compiler()) as pool:
            seen = []
            callbacks = [self.prototype(lambda *_, i=i: seen.append(i) or 0) for i in range(7)]
            tasks = (_Task * 7)(*(_Task(ctypes.cast(cb, ctypes.c_void_p), None, None, None, None)
                                 for cb in callbacks))
            parents = [(), (), (), (0,), (3,), (4,), (1, 2, 5)]
            counts, first = (1, 1, 1, 0, 2, 1, 1), (0, 1, 2, 3, 3, 5, 6)
            dependencies = [(ctypes.c_uint64 * len(p))(*p) for p in parents]
            nodes = (_GraphNode * 7)(*(_GraphNode(
                ctypes.cast(ctypes.byref(tasks, first[i] * ctypes.sizeof(_Task)), ctypes.POINTER(_Task)),
                counts[i], dependencies[i], len(parents[i])) for i in range(7)))
            graph, api = ctypes.c_void_p(), pool._handle
            self.assertEqual(api.aks_graph_create(nodes, 7, ctypes.byref(graph)), 0)
            try:
                for _ in range(12):
                    seen.clear()
                    result = _Result()
                    self.assertEqual(api.aks_pool_run_graph(pool._pointer, graph, ctypes.byref(result)), 0)
                    self.assertEqual(result.completed, 7)
                    self.assertEqual(seen, [0, 3, 1, 2, 4, 5, 6])
            finally:
                self.assertEqual(api.aks_graph_destroy(graph), 0)

    def native_probe(self, name, marker):
        import aks.pool as module
        compiler = Compiler()
        source = Path(__file__).with_name(name+'.cpp')
        binary = compiler.cache / source.stem
        native = Path(module.__file__).parent / 'native'
        command = [compiler.identity['compiler'], *compiler.toolchain.flags,
            '-std=c++17', '-pthread', '-I' + str(native), str(source), str(self.pool.library),
            '-lstdc++', '-Wl,-rpath,' + str(self.pool.library.parent), '-o', str(binary)]
        gcc = os.environ.get('AKS_GCC_ROOT')
        if gcc: command.append('-Wl,-rpath,' + str(Path(gcc) / 'lib64'))
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
        result = subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=45)
        print(result.stdout, end='')
        self.assertIn(marker, result.stdout)

    def test_child_advances_while_unrelated_branch_is_blocked(self):
        for mode in ('ctypes', 'native'):
            child_done = threading.Event()
            branch_started = threading.Event()
            def slow():
                branch_started.set()
                return 0 if child_done.wait(5) else 81
            def child():
                if not branch_started.wait(5): return 82
                child_done.set()
                return 0
            plan = self.pool.prepare_graph((self.call(lambda: 0), self.call(slow), self.call(child)),
                dependencies=((0, 2),), policy='ready', dispatch=mode, buffer_checks='native')
            for _ in range(4):
                child_done.clear(); branch_started.clear()
                plan()
                self.assertTrue(child_done.is_set())

    def test_failure_cancels_successors_and_replay_recovers(self):
        state, writes = dict(fail=True), []
        first = self.call(lambda: 73 if state['fail'] else 0)
        tail = self.call(lambda: writes.append(1) or 0)
        for mode in ('ctypes', 'native'):
            state['fail'] = True
            plan = self.pool.prepare_graph((first, tail), dependencies=((0, 1),), policy='ready', dispatch=mode)
            count = len(writes)
            with self.assertRaises(PoolError) as error: plan()
            self.assertEqual((error.exception.failed_task, error.exception.task_status), (0, 73))
            self.assertEqual(len(writes), count)
            state['fail'] = False
            plan()
            self.assertEqual(len(writes), count + 1)

    def test_reverse_chain_continuations_preserve_failure_cancel_and_trace(self):
        for mode in ('ctypes', 'native'):
            state = dict(fail=-1, cancel=-1)
            seen = []
            def work(index):
                seen.append(index)
                if index == state['fail']: return 79
                if index == state['cancel']:
                    return 0 if self.pool.cancel() else 80
                return 0
            calls = tuple(self.call(lambda i=i: work(i)) for i in range(17))
            plan = self.pool.prepare_graph(calls, dependencies=tuple((i, i-1) for i in range(16, 0, -1)),
                                          policy='ready', dispatch=mode)
            for kind in ('normal', 'fail', 'normal', 'cancel', 'normal'):
                seen.clear()
                state.update(fail=7 if kind == 'fail' else -1, cancel=7 if kind == 'cancel' else -1)
                with self.pool.trace() as capture:
                    if kind == 'normal': plan()
                    else:
                        with self.assertRaises(PoolError) as error: plan()
                        self.assertEqual(error.exception.completed, 9 if kind == 'fail' else 10)
                        if kind == 'fail':
                            self.assertEqual((error.exception.failed_task, error.exception.task_status), (7, 79))
                        else: self.assertEqual(error.exception.status, 4)
                expected = list(range(16, -1 if kind == 'normal' else 6, -1))
                self.assertEqual(seen, expected)
                self.assertEqual([r['task'] for r in capture.records], expected)
                self.assertEqual(len({r['tid'] for r in capture.records}), 1)
                for previous, following in zip(capture.records, capture.records[1:]):
                    self.assertLessEqual(previous['finished_ns'], following['started_ns'])

    def test_cancel_wakes_idle_workers_and_drains_running_work(self):
        for mode in ('ctypes', 'native'):
            entered, release = threading.Event(), threading.Event()
            self.addCleanup(release.set)
            writes = []
            def work():
                entered.set()
                return 0 if release.wait(5) else 84
            plan = self.pool.prepare_graph((self.call(work), self.call(lambda: writes.append(1) or 0)),
                dependencies=((0, 1),), policy='ready', dispatch=mode)
            with ThreadPoolExecutor(1) as executor:
                future = executor.submit(plan)
                try:
                    self.assertTrue(entered.wait(3))
                    self.assertTrue(self.pool.cancel())
                    self.assertFalse(future.done())
                finally: release.set()
                with self.assertRaises(PoolError) as error: future.result(5)
                self.assertEqual(error.exception.status, 4)
                self.assertEqual(error.exception.completed, 1)
                self.assertEqual(writes, [])
            plan()
            self.assertEqual(writes, [1])

    def test_raw_graph_validation_empty_groups_and_descriptor_copy(self):
        api = self.pool._handle
        callback = self.prototype(lambda *_: 0)
        tasks = (_Task * 1)(_Task(ctypes.cast(callback, ctypes.c_void_p), None, None, None, None))
        dependencies = [(ctypes.c_uint64 * 1)(i) for i in (0, 1)]
        nodes = (_GraphNode * 3)(_GraphNode(None, 0, None, 0),
            _GraphNode(None, 0, dependencies[0], 1), _GraphNode(tasks, 1, dependencies[1], 1))
        graph = ctypes.c_void_p()
        self.assertEqual(api.aks_graph_create(nodes, 3, ctypes.byref(graph)), 0)
        try:
            tasks[0].function = None
            nodes[2].dependencies = None
            for _ in range(3):
                result = _Result()
                self.assertEqual(api.aks_pool_run_graph(self.pool._pointer, graph, ctypes.byref(result)), 0)
                self.assertEqual(result.completed, 1)
        finally: self.assertEqual(api.aks_graph_destroy(graph), 0)
        for edges in ((0,), (2,), (1, 1)):
            parent = (ctypes.c_uint64 * len(edges))(*edges)
            invalid = (_GraphNode * 2)(_GraphNode(None, 0, parent, len(edges)), _GraphNode(None, 0, None, 0))
            graph = ctypes.c_void_p()
            self.assertEqual(api.aks_graph_create(invalid, 2, ctypes.byref(graph)), 1)
            self.assertFalse(graph)
        cycle = (_GraphNode * 2)(_GraphNode(None, 0, dependencies[1], 1), _GraphNode(None, 0, dependencies[0], 1))
        self.assertEqual(api.aks_graph_create(cycle, 2, ctypes.byref(graph)), 1)
        self.assertEqual(self.pool.prepare_graph((), policy='ready')(), ())

    def test_nested_submission_rejected(self):
        inner = self.pool.prepare_graph((self.call(lambda: 0),), policy='ready')
        statuses = []
        def nested():
            try: inner()
            except PoolError as error:
                statuses.append(error.status)
                return 0
            return 83
        self.pool.prepare_graph((self.call(nested),), policy='ready')()
        self.assertEqual(statuses, [6])

    def test_long_chain_and_fanout_through_empty_groups_replay(self):
        for mode in ('ctypes', 'native'):
            seen = []
            calls = tuple(self.call(lambda i=i: seen.append(i) or 0) for i in range(96))
            plan = self.pool.prepare_graph(calls, dependencies=tuple((i, i + 1) for i in range(95)),
                                          policy='ready', dispatch=mode)
            for _ in range(8):
                seen.clear()
                plan()
                self.assertEqual(seen, list(range(96)))

        # The second branch must wake a parked worker, even across empty nodes.
        entered, released = threading.Event(), threading.Event()
        def first():
            entered.set()
            return 0 if released.wait(5) else 86
        def second():
            if not entered.wait(5): return 87
            released.set()
            return 0
        callbacks = [self.prototype(lambda *_: 0), self.prototype(lambda *_: first()),
                     self.prototype(lambda *_: second())]
        tasks = [(_Task * 1)(_Task(ctypes.cast(cb, ctypes.c_void_p), None, None, None, None))
                 for cb in callbacks]
        parents = [(ctypes.c_uint64 * 1)(i) for i in (0, 1)]
        nodes = (_GraphNode * 4)(_GraphNode(tasks[0], 1, None, 0),
            _GraphNode(None, 0, parents[0], 1), _GraphNode(tasks[1], 1, parents[1], 1),
            _GraphNode(tasks[2], 1, parents[1], 1))
        graph = ctypes.c_void_p()
        api = self.pool._handle
        self.assertEqual(api.aks_graph_create(nodes, 4, ctypes.byref(graph)), 0)
        try:
            for _ in range(12):
                entered.clear(); released.clear()
                result = _Result()
                self.assertEqual(api.aks_pool_run_graph(self.pool._pointer, graph, ctypes.byref(result)), 0)
                self.assertEqual(result.completed, 3)
        finally:
            self.assertEqual(api.aks_graph_destroy(graph), 0)

    def test_simultaneous_failures_report_earliest_task_after_drain(self):
        for mode in ('ctypes', 'native'):
            barrier = threading.Barrier(2, timeout=5)
            fail = [True]
            writes = []
            def work(code):
                barrier.wait()
                return code if fail[0] else 0
            plan = self.pool.prepare_graph((self.call(lambda: work(71)), self.call(lambda: work(72)),
                self.call(lambda: writes.append(1) or 0)), dependencies=((0, 2), (1, 2)),
                policy='ready', dispatch=mode)
            with self.assertRaises(PoolError) as error:
                plan()
            self.assertEqual((error.exception.failed_task, error.exception.task_status), (0, 71))
            self.assertEqual(writes, [])
            fail[0] = False
            plan()
            self.assertEqual(writes, [1])

    def test_group_claims_exact_once_failure_cancel_and_replay(self):
        for workers in (1, 4):
            with NativePool(workers, compiler=Compiler()) as pool:
                seen = []
                state = dict(fail=-1, block=False)
                entered, release = threading.Event(), threading.Event()
                self.addCleanup(release.set)
                def work(index):
                    if index == 0 and state['block']:
                        entered.set()
                        if not release.wait(5): return 91
                    if index == state['fail']: return 92
                    seen.append(index)
                    return 0
                callbacks = [self.prototype(lambda *_, i=i: work(i)) for i in range(65)]
                tasks = (_Task * 65)(*(_Task(ctypes.cast(cb, ctypes.c_void_p), None, None, None, None)
                                       for cb in callbacks))
                parent = (ctypes.c_uint64 * 1)(0)
                tail = ctypes.cast(ctypes.byref(tasks, 64 * ctypes.sizeof(_Task)), ctypes.POINTER(_Task))
                nodes = (_GraphNode * 2)(_GraphNode(tasks, 64, None, 0), _GraphNode(tail, 1, parent, 1))
                graph = ctypes.c_void_p()
                api = pool._handle
                self.assertEqual(api.aks_graph_create(nodes, 2, ctypes.byref(graph)), 0)
                def run():
                    result = _Result()
                    status = api.aks_pool_run_graph(pool._pointer, graph, ctypes.byref(result))
                    return status, result
                try:
                    for _ in range(8):
                        seen.clear()
                        status, result = run()
                        self.assertEqual((status, result.completed), (0, 65))
                        self.assertEqual(sorted(seen), list(range(65)))
                        self.assertEqual(seen[-1], 64)
                    if workers == 1:
                        seen.clear()
                        state['fail'] = 3
                        status, result = run()
                        self.assertEqual((status, result.completed, result.failed_task, result.task_status),
                                         (3, 3, 3, 92))
                        self.assertEqual(seen, [0, 1, 2])
                        state.update(fail=-1, block=True)
                        seen.clear()
                        with ThreadPoolExecutor(1) as executor:
                            future = executor.submit(run)
                            try:
                                self.assertTrue(entered.wait(3))
                                self.assertTrue(pool.cancel())
                                self.assertFalse(future.done())
                            finally: release.set()
                            status, result = future.result(5)
                        self.assertEqual((status, result.completed), (4, 1))
                        self.assertEqual(seen, [0])
                        state['block'] = False
                        seen.clear()
                        status, result = run()
                        self.assertEqual((status, result.completed), (0, 65))
                        self.assertEqual(seen, list(range(65)))
                finally:
                    self.assertEqual(api.aks_graph_destroy(graph), 0)

    def test_shared_graph_serializes_concurrent_raw_submissions(self):
        state = dict(active=0, violations=0, completed=0)
        lock = threading.Lock()
        def begin():
            with lock:
                state['active'] += 1
                if state['active'] != 1: state['violations'] += 1
            return 0
        def end():
            with lock:
                if state['active'] != 1: state['violations'] += 1
                state['active'] -= 1
                state['completed'] += 1
            return 0
        plan = self.pool.prepare_graph((self.call(begin), self.call(end)), dependencies=((0, 1),), policy='ready')
        def run(_):
            result = _Result()
            status = self.pool._handle.aks_pool_run_graph(self.pool._pointer, plan._graph._pointer, ctypes.byref(result))
            return status, result.completed
        with ThreadPoolExecutor(4) as executor:
            self.assertEqual(list(executor.map(run, range(80))), [(0, 2)] * 80)
        self.assertEqual(state, dict(active=0, violations=0, completed=80))

    def test_inherited_graph_and_pool_reject_before_locking(self):
        plan = self.pool.prepare_graph((self.call(lambda: 0),), policy='ready')
        read_fd, write_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(read_fd)
            result = _Result()
            api = self.pool._handle
            statuses = bytes((api.aks_pool_run_graph(self.pool._pointer, plan._graph._pointer, ctypes.byref(result)),
                              api.aks_graph_destroy(plan._graph._pointer)))
            os.write(write_fd, statuses)
            os._exit(0)
        os.close(write_fd)
        try:
            self.assertEqual(os.read(read_fd, 2), bytes((7, 7)))
            self.assertEqual(os.waitpid(pid, 0)[1], 0)
        finally: os.close(read_fd)
        plan()


if __name__ == '__main__': unittest.main()
