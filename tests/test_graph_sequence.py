"""Submission-wide barriers with compact grids and invocation-local bindings."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest

from aks.grid_launch import _GridBinding, _GridPointer, _GridStage, _NativeGraphSequence, _NativeGrid
from aks.pool import NativePool, PoolError, _GraphNode, _NativeGraph, _Result, _Task
from aks.runtime import Compiler
from test_grid_window import FUNCTION, make_grid, run_grid


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 execution required')
class GraphSequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = NativePool(4, compiler=Compiler())

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def run_sequence(self, sequence, bindings=None, pool=None):
        pool = pool or self.pool
        result = _Result()
        with pool._borrow():
            if bindings is None:
                status = pool._handle.aks_pool_run_graph_sequence(pool._pointer, sequence._pointer, C.byref(result))
            else:
                status = pool._handle.aks_pool_run_graph_sequence_bound(pool._pointer, sequence._pointer,
                    bindings, len(bindings), C.byref(result))
        return status, result

    def fixture(self, slots=2):
        count, panels, stride = 37, 7, 64
        source = (C.c_int32 * panels)(*range(panels))
        shared = (C.c_int32 * panels)()
        output = (C.c_int32 * count)()
        scratch = (C.c_uint8 * (slots * stride + 64))()
        for i in range(slots * stride, len(scratch)):
            scratch[i] = 173
        state = dict(prepared=0, consumers=0, fail_prepare=-1, fail_compute=-1, hook=None)
        errors = []

        def produce(inputs, outputs, strides, workspace):
            index = C.cast(inputs[0], C.POINTER(C.c_int32))[0]
            if state['hook']:
                state['hook']()
            if index == state['fail_prepare']:
                return 71
            values = C.cast(inputs[1], C.POINTER(C.c_int32))
            C.cast(outputs[0], C.POINTER(C.c_int32))[0] = values[index] * 3
            state['prepared'] += 1
            return 0

        def consume(inputs, outputs, strides, workspace):
            index = C.cast(inputs[0], C.POINTER(C.c_int32))[0]
            if state['prepared'] != panels:
                errors.append('consumer before all preparation completed')
                return 92
            if index == state['fail_compute']:
                return 73
            values = C.cast(inputs[1], C.POINTER(C.c_int32))
            value = sum(values[i] for i in range(panels)) + index
            C.cast(workspace, C.POINTER(C.c_int32))[0] = value
            C.cast(outputs[0], C.POINTER(C.c_int32))[0] = value
            state['consumers'] += 1
            return 0

        functions = (FUNCTION(produce), FUNCTION(consume))
        inputs = [(C.c_void_p * 2)(None, C.addressof(array)) for array in (source, shared)]
        outputs = [(C.c_void_p * 1)(C.addressof(array)) for array in (shared, output)]
        ip = (_GridPointer * 2)(_GridPointer(0, 0), _GridPointer(0, -1))
        op = (_GridPointer * 1)(_GridPointer(4, -1))
        tasks = [(_Task * 1)(_Task(C.cast(f, C.c_void_p), a, b, None, C.addressof(scratch)))
                 for f, a, b in zip(functions, inputs, outputs)]
        grids = []
        for task, extent, step in zip(tasks, (panels, count), (0, stride)):
            stage = (_GridStage * 1)(_GridStage(task[0], ip, 2, op, 1, step, None, 0))
            grids.append(_NativeGrid(self.pool, stage, (extent,), slots=slots))
            grids[-1]._errors = errors
        sequence = _NativeGraphSequence(self.pool, grids)
        sequence._fixture_owners = (functions, inputs, outputs, source, shared, output, scratch, tasks)
        return sequence, state, errors, source, output, scratch, tasks

    def test_fresh_inputs_and_bounded_scratch(self):
        for slots in (1, 2, 4):
            seq, state, errors, source, output, scratch, tasks = self.fixture(slots)
            for seed in (1, 17, -8):
                source[:] = [seed + i for i in range(len(source))]
                state.update(prepared=0, consumers=0)
                status, result = self.run_sequence(seq)
                self.assertEqual((status, result.completed), (0, 44))
                self.assertEqual(list(output), [3 * sum(source) + i for i in range(37)])
                self.assertEqual(list(scratch)[slots * 64:], [173] * 64)
                self.assertFalse(errors)

    def test_errors_stop_later_graph_and_preserve_global_index(self):
        seq, state, errors, source, output, scratch, tasks = self.fixture()
        state['fail_prepare'] = 0
        status, result = self.run_sequence(seq)
        self.assertEqual((status, result.failed_task, result.task_status), (3, 0, 71))
        self.assertEqual(result.completed, state['prepared'] + state['consumers'])
        self.assertEqual(state['consumers'], 0)
        state.update(prepared=0, fail_prepare=-1, fail_compute=3)
        status, result = self.run_sequence(seq)
        self.assertEqual((status, result.failed_task, result.task_status), (3, 10, 73))
        self.assertEqual(result.completed, state['prepared'] + state['consumers'])
        state.update(prepared=0, consumers=0, fail_compute=-1)
        self.assertEqual(self.run_sequence(seq)[0], 0)
        self.assertFalse(errors)

    def test_binding_preflight_is_atomic_and_accepted_pointers_are_cleared(self):
        seq, state, errors, source, output, scratch, tasks = self.fixture()
        invalid = (_GridBinding * 2)(_GridBinding(tasks[0], 1), _GridBinding(tasks[1], 2))
        self.assertEqual(self.run_sequence(seq, invalid)[0], 1)
        self.assertEqual(state['prepared'], 0)
        self.assertEqual(self.run_sequence(seq)[0], 0)
        bindings = (_GridBinding * 2)(*(_GridBinding(task, 1) for task in tasks))
        for fail in (True, False):
            state.update(prepared=0, consumers=0, fail_prepare=0 if fail else -1)
            self.assertEqual(self.run_sequence(seq, bindings)[0], 3 if fail else 0)
            self.assertEqual(self.run_sequence(seq)[0], 1)
            for graph in seq._graphs:
                self.assertEqual(run_grid(self.pool, graph)[0], 1)
        self.assertFalse(errors)

    def test_cancellation_drains_and_stops_compute_then_replays(self):
        seq, state, errors, source, output, scratch, tasks = self.fixture()
        started, release = threading.Event(), threading.Event()
        def block():
            started.set()
            if not release.wait(10):
                errors.append('release timeout')
        state['hook'] = block
        with ThreadPoolExecutor(1) as executor:
            pending = executor.submit(self.run_sequence, seq)
            try:
                self.assertTrue(started.wait(10))
                self.assertEqual(self.pool._handle.aks_pool_cancel(self.pool._pointer), 1)
                self.assertFalse(pending.done())
            finally:
                release.set()
            status, result = pending.result(timeout=10)
            self.assertEqual(status, 4)
            self.assertEqual(result.completed, state['prepared'] + state['consumers'])
        self.assertEqual(state['consumers'], 0)
        state.update(prepared=0, consumers=0, hook=None)
        self.assertEqual(self.run_sequence(seq)[0], 0)
        self.assertFalse(errors)

    def test_rebinding_new_addresses_and_cancellation_cleanup(self):
        seq, state, errors, source, output, scratch, tasks = self.fixture()
        new_source = (C.c_int32 * 7)(*range(100, 107))
        new_shared, new_output = (C.c_int32 * 7)(), (C.c_int32 * 37)()
        pointers = ((C.c_void_p * 2)(None, C.addressof(new_source)),
                    (C.c_void_p * 2)(None, C.addressof(new_shared)))
        destinations = ((C.c_void_p * 1)(C.addressof(new_shared)),
                        (C.c_void_p * 1)(C.addressof(new_output)))
        fresh = [(_Task * 1)(_Task(t[0].function, a, b, None, C.addressof(scratch)))
                 for t, a, b in zip(tasks, pointers, destinations)]
        bindings = (_GridBinding * 2)(*(_GridBinding(t, 1) for t in fresh))
        self.assertEqual(self.run_sequence(seq, bindings)[0], 0)
        self.assertEqual(list(new_output), [3 * sum(new_source) + i for i in range(37)])
        self.assertEqual(list(output), [0] * 37)
        started, release = threading.Event(), threading.Event()
        state.update(prepared=0, consumers=0)
        def block():
            started.set()
            if not release.wait(10):
                errors.append('release timeout')
        state['hook'] = block
        with ThreadPoolExecutor(1) as executor:
            pending = executor.submit(self.run_sequence, seq, bindings)
            try:
                self.assertTrue(started.wait(10))
                self.assertEqual(self.pool._handle.aks_pool_cancel(self.pool._pointer), 1)
            finally:
                release.set()
            status, result = pending.result(timeout=10)
            self.assertEqual(status, 4)
            self.assertEqual(result.completed, state['prepared'] + state['consumers'])
        self.assertEqual(state['consumers'], 0)
        self.assertEqual(self.run_sequence(seq)[0], 1)
        self.assertFalse(errors)

    def test_nested_submission_rejected(self):
        nested = _NativeGraphSequence(self.pool, ())
        statuses = []
        outer = make_grid(self.pool, (1,),
            (lambda p: statuses.append(self.run_sequence(nested)[0]) or 0,), ((),))
        self.assertEqual(self.run_sequence(_NativeGraphSequence(self.pool, (outer,)))[0], 0)
        self.assertEqual(statuses, [6])

    def test_c_api_without_python_and_inherited_handle_rejection(self):
        compiler = self.pool.compiler
        source = Path(__file__).with_name('native_graph_sequence_probe.c')
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / 'probe'
            command = [compiler.identity['compiler'], *compiler.toolchain.flags, '-std=c11', '-O2',
                       str(source), '-I', str(source.parent.parent / 'python/aks/native'),
                       str(self.pool.library), '-Wl,-rpath,' + str(self.pool.library.parent), '-o', str(binary)]
            built = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            executed = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
            self.assertEqual(executed.returncode, 0, executed.stdout + executed.stderr)
            self.assertIn('GRAPH_SEQUENCE_C_PASS', executed.stdout)

    def test_empty_grids_duplicates_pool_views_and_mixed_graphs(self):
        events = []
        empty = make_grid(self.pool, (0,), (lambda p: 99,), ((),))
        tail = make_grid(self.pool, (3,), (lambda p: events.append(('tail', p)) or 0,), ((),))
        callback = FUNCTION(lambda *args: events.append(('prepare',)) or 0)
        task = (_Task * 1)(_Task(C.cast(callback, C.c_void_p), None, None, None, None))
        nodes = (_GraphNode * 1)(_GraphNode(task, 1, None, 0))
        first = _NativeGraph(self.pool, nodes)
        seq = _NativeGraphSequence(self.pool, (empty, first, tail))
        with self.pool._worker_view(2) as view:
            status, result = self.run_sequence(seq, pool=view)
        self.assertEqual((status, result.completed), (0, 4))
        self.assertEqual(events[0], ('prepare',))
        with self.assertRaises(PoolError):
            _NativeGraphSequence(self.pool, (tail, tail))
        status, result = self.run_sequence(_NativeGraphSequence(self.pool, ()))
        self.assertEqual((status, result.completed), (0, 0))

    def test_opposing_sequences_on_two_pools_do_not_deadlock(self):
        lock, events = threading.Lock(), []
        def action(index):
            with lock:
                events.append(index)
            return 0
        graphs = tuple(make_grid(self.pool, (9,), (lambda p, i=i: action(i),), ((),)) for i in range(2))
        a = _NativeGraphSequence(self.pool, graphs)
        b = _NativeGraphSequence(self.pool, reversed(graphs))
        with NativePool(2, compiler=self.pool.compiler) as other, ThreadPoolExecutor(2) as executor:
            for _ in range(3):
                first = executor.submit(self.run_sequence, a)
                second = executor.submit(self.run_sequence, b, pool=other)
                self.assertEqual(first.result(timeout=10)[0], 0)
                self.assertEqual(second.result(timeout=10)[0], 0)
        self.assertEqual(len(events), 108)

    def test_small_preparation_then_full_worker_grid(self):
        events = []
        def finish(index):
            self.assertEqual(sorted(events[:6]), [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)])
            events.append((3, index[0]))
            return 0
        grids = [make_grid(self.pool, (extent,),
                    (lambda p, stage=stage: events.append((stage, p[0])) or 0,), ((),))
                 for stage, extent in enumerate((1, 2, 3))]
        grids.append(make_grid(self.pool, (65,), (finish,), ((),)))
        sequence = _NativeGraphSequence(self.pool, grids)
        for _ in range(3):
            events.clear()
            status, result = self.run_sequence(sequence)
            self.assertEqual((status, result.completed), (0, 71))
            self.assertEqual(sorted(events[6:]), [(3, i) for i in range(65)])


if __name__ == '__main__':
    unittest.main()
