from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
import gc
import os
from pathlib import Path
import select
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import ExecutionResources, FunctionBundle, Loop, LoopCall, jit, program_id
from aks.grid_launch import _NativeGraphSequence
from aks.pool import NativePool, PoolError, _Result
from aks.runtime import Compiler, PreparedCall
from aks import shared_pool


def grid_value(x):
    return x * 2 + program_id(0).cast('f32')


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm required')
class NativeSharedPoolTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'shared-pool'
        self.compiler = Compiler(cache_dir=self.root / 'cache')
        original = os.sched_getaffinity(0)
        self.addCleanup(os.sched_setaffinity, 0, original)
        self.cpus = tuple(sorted(original)[:4])
        self.assertEqual(len(self.cpus), 4)
        os.sched_setaffinity(0, self.cpus)

    def lease(self, cpus=None):
        cpus = cpus or self.cpus
        value = shared_pool.acquire(len(cpus), compiler=self.compiler, cpus=cpus)
        self.addCleanup(value.close)
        return value

    def callback(self, action):
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)
        callback = prototype(lambda *_: action())
        return PreparedCall(SimpleNamespace(_call=callback, _check_target=lambda *_: None),
                            (), (), np.empty(0, 'u1'))

    def test_normal_entries_share_execution_context_close_independently_and_export(self):
        x = np.arange(33, dtype='f4')
        for backend in ('c', 'llvm'):
            with ExitStack() as stack:
                functions = [stack.enter_context(jit(grid_value, compiler=self.compiler, backend=backend))
                             for _ in range(4)]
                compiled = [fn[7].compile(x) for fn in functions]
                calls = [stack.enter_context(exe.prepare(x)) for exe in compiled]
                self.assertTrue(all(fn.pool._shared_root is functions[0].pool._shared_root
                                    for fn in functions))
                for fn in functions:
                    self.assertEqual(tuple(w['cpu'] for w in fn.pool.workers), self.cpus)
                expected = x[None] * 2 + np.arange(7, dtype='f4')[:, None]
                with ThreadPoolExecutor(4) as executor:
                    for value in executor.map(lambda call: call(), calls):
                        np.testing.assert_array_equal(value, expected)
                functions[0].close()
                self.assertIsNone(functions[0].pool._shared_root)
                with self.assertRaisesRegex(RuntimeError, 'closed'):
                    calls[0]()
                np.testing.assert_array_equal(calls[1](), expected)
                bundle = compiled[1].export(self.root / (backend + '-bundle'))
                with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('recompiled')):
                    with FunctionBundle(bundle).load(pool=functions[2].pool) as loaded:
                        np.testing.assert_array_equal(loaded(x), expected)
                for fn in functions[1:]:
                    fn.close()
                self.assertTrue(all(fn.pool._shared_root is None for fn in functions))

    def test_all_submission_families_preserve_cancellation_domains(self):
        owner, peer = self.lease(), self.lease()
        view = owner._worker_view(2)
        for family in ('stages', 'graph', 'sequence', 'loop'):
            entered, release, peer_entered = threading.Event(), threading.Event(), threading.Event()
            blocked = self.callback(lambda: (entered.set(), release.wait(10), 0)[-1])
            tail = self.callback(lambda: 0)
            if family == 'stages':
                call = view.prepare_stages(((blocked,), (tail,)))
            elif family == 'loop':
                call = view.prepare_loop((Loop(0, 1, (LoopCall(blocked), LoopCall(tail))),))
            else:
                graph = view.prepare_graph((blocked, tail), dependencies=((0, 1),), policy='ready')
                if family == 'graph':
                    call = graph
                else:
                    sequence = _NativeGraphSequence(view, (graph._graph,))
                    def call():
                        result = _Result()
                        with view._borrow():
                            status = view._handle.aks_pool_run_graph_sequence(
                                view._pointer, sequence._pointer, ctypes.byref(result))
                        if status:
                            raise PoolError(status, result)
            peer_call = self.callback(lambda: peer_entered.set() or 0)
            with ThreadPoolExecutor(2) as executor:
                active = executor.submit(call)
                self.assertTrue(entered.wait(5), family)
                queued = executor.submit(peer.run, (peer_call,))
                try:
                    self.assertFalse(peer_entered.wait(.02))
                    self.assertFalse(peer.cancel(), family)
                    self.assertTrue(owner.cancel(), family)
                finally:
                    release.set()
                with self.assertRaises(PoolError) as error:
                    active.result(5)
                self.assertEqual(error.exception.status, 4)
                queued.result(5)
            self.assertFalse(owner.cancel())
            owner.run((tail,))
        view.close()

    def test_closing_peer_does_not_wait_for_another_lease(self):
        owner, peer = self.lease(), self.lease()
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()
        blocked = self.callback(lambda: (entered.set(), release.wait(10), 0)[-1])
        with ThreadPoolExecutor(2) as executor:
            running = executor.submit(owner.run, (blocked,))
            self.assertTrue(entered.wait(5))
            closing = executor.submit(lambda: (peer.close(), closed.set()))
            try:
                self.assertTrue(closed.wait(3))
            finally:
                release.set()
            running.result(5)
            closing.result(5)
        owner.run((self.callback(lambda: 0),))

    def test_concurrent_acquisition_affinity_and_root_release(self):
        with ThreadPoolExecutor(4) as executor:
            leases = list(executor.map(lambda _: self.lease(), range(8)))
        self.assertEqual(len({id(p._shared_root) for p in leases}), 1)
        original = weakref.ref(leases[0]._shared_root)
        separate = self.lease(self.cpus[:2])
        self.assertIsNot(separate._shared_root, original())
        for lease in leases:
            lease.close()
        gc.collect()
        self.assertIsNone(original())
        separate.run((self.callback(lambda: 0),))

    def test_reentrancy_and_trace_lifetimes(self):
        owner, peer = self.lease(), self.lease()
        statuses = []
        def nested():
            try:
                peer.run(())
            except PoolError as error:
                statuses.append(error.status)
            return 0
        with owner.trace() as trace:
            owner.run((self.callback(nested),))
            with self.assertRaisesRegex(RuntimeError, 'finish'):
                owner.close()
        self.assertEqual(statuses, [6])
        self.assertEqual(trace.summary['count'], 1)
        owner.close()
        peer.run((self.callback(lambda: 0),))

    def test_worker_cannot_create_new_pool_or_lease(self):
        owner = self.lease()
        before = {p.name for p in Path('/proc/self/task').iterdir()}
        errors = []
        def nested():
            cpu = tuple(os.sched_getaffinity(0))
            for create in (lambda: NativePool(1, compiler=self.compiler, cpus=cpu),
                           lambda: shared_pool.acquire(1, compiler=self.compiler, cpus=cpu)):
                try:
                    create()
                except PoolError as error:
                    errors.append(error.status)
            return 0
        owner.run((self.callback(nested),))
        self.assertEqual(errors, [6, 6])
        self.assertEqual({p.name for p in Path('/proc/self/task').iterdir()}, before)
        with NativePool(1, compiler=self.compiler, cpus=self.cpus[:1]) as external:
            external.run(())

    @unittest.skipUnless(hasattr(os, 'fork'), 'requires fork')
    def test_fork_resets_registry_and_lock(self):
        parent = self.lease()
        held, release = threading.Event(), threading.Event()
        def hold():
            with shared_pool._lock:
                held.set()
                release.wait(10)
        thread = threading.Thread(target=hold)
        thread.start()
        self.assertTrue(held.wait(5))
        reader, writer = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                os.close(reader)
                assert not shared_pool._roots
                try:
                    parent.run(())
                except PoolError as error:
                    assert error.status == 7
                else:
                    raise AssertionError('inherited lease accepted')
                # An imported numerical runtime can narrow the child's affinity at fork.
                # Reapply the test's allocated CPU set before requesting that exact pool.
                os.sched_setaffinity(0, self.cpus)
                with shared_pool.acquire(4, compiler=self.compiler, cpus=self.cpus) as fresh:
                    fresh.run(())
                os.write(writer, b'pass')
                os._exit(0)
            except BaseException:
                os._exit(1)
        os.close(writer)
        try:
            ready, _, _ = select.select([reader], [], [], 10)
            if not ready:
                os.kill(pid, 9)
            self.assertTrue(ready)
            self.assertEqual(os.read(reader, 4), b'pass')
        finally:
            release.set()
            thread.join(10)
            os.close(reader)
            _, status = os.waitpid(pid, 0)
        self.assertEqual(status, 0)
