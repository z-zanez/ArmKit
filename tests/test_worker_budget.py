"""Actual worker-budget views, ownership, tuning and compiler-free reuse."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import replace
from itertools import count
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import (Kernel, Schedule, TuningConfig, TuningDatabase, input_tensor,
                 tune_cached, export_bundle, OperatorBundle, export_program, ProgramBundle)
from aks.pool import NativePool, PoolError, _Result
from aks.runtime import Compiler, PreparedCall


class WorkerBudgetOwnershipTests(unittest.TestCase):
    def fake_pool(self, parent=None):
        pool = NativePool.__new__(NativePool)
        pool._pid, pool._pointer = os.getpid(), ctypes.c_void_p(1)
        pool._condition, pool._borrowed, pool._closing = threading.Condition(), 0, False
        pool._parent = parent
        pool._handle = SimpleNamespace(aks_pool_destroy=lambda *_: 0)
        return pool

    def test_borrow_protects_root_and_releases_on_closed_child(self):
        root = self.fake_pool()
        child = self.fake_pool(root)
        with child._borrow():
            self.assertEqual((root._borrowed, child._borrowed), (1, 1))
        self.assertEqual((root._borrowed, child._borrowed), (0, 0))
        child.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            with child._borrow(): pass
        self.assertEqual(root._borrowed, 0)
        root.close()

    def test_root_close_drains_borrowed_view_and_invalidates_replay(self):
        root, closed = self.fake_pool(), threading.Event()
        child = self.fake_pool(root)
        child._acquire_borrow()
        thread = threading.Thread(target=lambda: (root.close(), closed.set()))
        thread.start()
        try:
            self.assertFalse(closed.wait(.05))
        finally:
            child._release_borrow()
            thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertTrue(closed.is_set())
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            with child._borrow(): pass
        child.close()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeWorkerBudgetTests(unittest.TestCase):
    def setUp(self):
        if len(os.sched_getaffinity(0)) < 4: self.skipTest('needs four CPUs')
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.compiler = Compiler(cache_dir=self.root/'cache')
        self.pool = NativePool(4, compiler=self.compiler)
        self.addCleanup(self.pool.close)

    def callback(self, action):
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)
        function = prototype(lambda *_: action())
        return PreparedCall(SimpleNamespace(_call=function, _check_target=lambda *_: None),
                            (), (), np.empty(0, 'u1'))

    def test_no_new_threads_budget_transitions_graphs_loops_and_traces(self):
        from aks.loop import Loop, LoopCall
        tids = {p.name for p in Path('/proc/self/task').iterdir()}
        views = [self.pool._worker_view(n) for n in (1, 2, 3, 4)]
        self.assertEqual(tids, {p.name for p in Path('/proc/self/task').iterdir()})
        self.assertIs(views[1], self.pool._worker_view(2))
        self.assertIs(views[0], views[2]._worker_view(1))
        for bad in (0, 5, True, 2.0):
            with self.assertRaises(ValueError): self.pool._worker_view(bad)
        for view in views:
            self.assertEqual(view.workers, self.pool.workers[:len(view.cpus)])
        for step in range(12):
            for view in (views if step % 2 else views[::-1]):
                seen = []
                calls = [self.callback(lambda i=i: seen.append(i) or 0) for i in range(9)]
                allowed = {w['tid'] for w in view.workers}
                for policy in ('static', 'dynamic'):
                    seen.clear()
                    with self.pool.trace() as trace:
                        view.prepare_stages((calls[:1], calls, (), calls[:2]),
                                            policies=[policy]*4)()
                    self.assertEqual(sorted(seen), sorted([0, *range(9), 0, 1]))
                    self.assertTrue({r['tid'] for r in trace.records} <= allowed)
                    if policy == 'static':
                        self.assertEqual({r['tid'] for r in trace.records}, allowed)
                for ready in (False, True):
                    plan = (view.prepare_graph(calls, policy='ready') if ready else
                            view.prepare_loop((Loop(0, 2, tuple(LoopCall(c) for c in calls)),)))
                    seen.clear()
                    with self.pool.trace() as trace: plan()
                    self.assertEqual(sorted(seen), sorted(list(range(9))*(1 if ready else 2)))
                    if ready:
                        self.assertTrue({r['tid'] for r in trace.records} <= allowed)
                    else:
                        self.assertEqual({r['tid'] for r in trace.records}, {threading.get_native_id()})
                        self.assertTrue(all(r['cpu'] in view.cpus for r in trace.records))
                before = os.sched_getaffinity(0)
                caller = self.callback(lambda: 0 if os.sched_getaffinity(0) == set(view.cpus) else 91)
                view.run((caller,), policy='caller')
                self.assertEqual(os.sched_getaffinity(0), before)

    def test_compiled_parallel_loop_and_grid_use_budget(self):
        from aks import Loop, LoopCall, jit
        from test_pool_trace import grid_value
        for backend in ('c', 'llvm'):
            for workers in (2, 3, 4, 2):
                view = self.pool._worker_view(workers)
                allowed = {w['tid'] for w in view.workers}
                x = input_tensor('x', (17, 5))
                value = np.arange(85, dtype='f4').reshape(17,5)
                executable = self.compiler.build(Kernel('budget_loop', x*2+1), backend=backend,
                    schedule=Schedule(threads=workers,task_rows=3,task_policy='static'),pool=self.pool)
                call = executable.prepare_launch(x=value)
                loop = view.prepare_loop((Loop(0,3,(LoopCall(call),)),))
                with self.pool.trace() as trace: loop()
                self.assertEqual({r['tid'] for r in trace.records}, allowed)
                np.testing.assert_array_equal(call.outputs[0],value*2+1)
                values = np.arange(5,dtype='f4')
                with jit(grid_value,backend=backend,compiler=self.compiler,pool=view) as function:
                    compiled = function[8].compile(values)
                    with compiled.prepare(values) as prepared, self.pool.trace() as trace:
                        np.testing.assert_array_equal(prepared(),values[None]+np.arange(8)[:,None])
                    self.assertTrue({r['tid'] for r in trace.records} <= allowed)
                    self.assertEqual(sorted(r['task'] for r in trace.records),list(range(8)))

    def test_shared_gate_cancellation_and_failure_recovery(self):
        small = self.pool._worker_view(1)
        other = self.pool._worker_view(2)
        entered, release, competitor = threading.Event(), threading.Event(), threading.Event()
        blocked = self.callback(lambda: (entered.set(), release.wait(5), 0)[-1])
        second = self.callback(lambda: competitor.set() or 0)
        with ThreadPoolExecutor(2) as executor:
            first = executor.submit(small.run, (blocked,))
            self.assertTrue(entered.wait(3))
            queued = executor.submit(other.run, (second,))
            try:
                self.assertFalse(competitor.wait(.05))
                self.assertTrue(self.pool.cancel())
            finally:
                release.set()
            with self.assertRaises(PoolError) as error: first.result(3)
            self.assertEqual(error.exception.status, 4)
            queued.result(3)
        for view in (small, other, self.pool):
            with self.assertRaises(PoolError): view.run((self.callback(lambda: 37),))
            view.run((self.callback(lambda: 0),))

    def test_idle_resume_across_stage_and_graph_budgets(self):
        views = tuple(self.pool._worker_view(n) for n in (1, 4, 2, 3))
        for replay in range(16):
            for view in views:
                seen = []
                calls = tuple(self.callback(lambda i=i: seen.append(i) or 0) for i in range(9))
                stages = view.prepare_stages((calls[:2], calls[2:]), policies=('static', 'dynamic'))
                graph = view.prepare_graph(calls, policy='ready')
                for plan in (stages, graph):
                    if replay % 2: time.sleep(.001)
                    seen.clear()
                    plan()
                    self.assertEqual(sorted(seen), list(range(9)))

    def test_raw_view_remains_destroyable_after_root_close(self):
        view = self.pool._worker_view(2)
        raw, api = view._pointer, view._handle
        self.pool.close()
        result, another = _Result(), ctypes.c_void_p()
        self.assertEqual(api.aks_pool_run(raw, None, 0, 0, ctypes.byref(result)), 1)
        self.assertEqual(api.aks_pool_view_create(raw, 1, ctypes.byref(another)), 1)
        self.assertFalse(another)
        with self.assertRaisesRegex(RuntimeError, 'closed'): view.run(())
        view.close()

    @patch('aks.tuning.time.perf_counter_ns', side_effect=count(1, 1000))
    def test_mixed_budget_tuning_cache_operator_and_program_deployment(self, clock):
        x = input_tensor('x', (33, 17))
        kernel = Kernel('budget_vector', x * 3 + 1)
        values = {'x': np.arange(33*17, dtype='f4').reshape(33, 17)}
        for backend in ('c', 'llvm'):
            configs = tuple(TuningConfig(Schedule(threads=w, task_rows=3, task_policy='static'), backend)
                            for w in (2, 4))
            options = dict(compiler=self.compiler, pool=self.pool, reference=kernel.interpret(**values),
                rtol=0, atol=0, environment={'scope':'worker-budget-contract'},
                rounds=2, repetitions=1, warmups=1, database=TuningDatabase(self.root/(backend+'.sqlite')))
            result = tune_cached(kernel, values, configs, **options)
            self.assertEqual([r['status'] for r in result.report['candidates']], ['measured']*2)
            self.assertEqual(result.configuration.schedule.threads, 2)
            self.assertEqual(len(result.executable.pool.cpus), 2)
            with patch.object(self.compiler, 'inspect', side_effect=AssertionError('cache replanned')):
                loaded = tune_cached(kernel, values, configs, **options)
            self.assertTrue(loaded.reused)
            values['x'] += 1
            np.testing.assert_array_equal(loaded.call()[0], values['x']*3+1)
            destination = export_bundle(result.executable, self.root/(backend+'-operator'))
            bindings = dict(values, output=result.call.outputs[0])
            graph = result.executable.pool.prepare_graph((result.call,), policy='ready')
            program = export_program(graph, self.root/(backend+'-program'), bindings=bindings)
            with patch('subprocess.run', side_effect=AssertionError('deployment compiled')):
                operator = OperatorBundle(destination).load(pool=self.pool)
                np.testing.assert_array_equal(operator(**values)[0], values['x']*3+1)
                with ProgramBundle(program).prepare(bindings, pool=self.pool) as prepared:
                    self.assertEqual(len(prepared._graph.pool.cpus), 2)
                    prepared()
                    np.testing.assert_array_equal(bindings['output'], values['x']*3+1)

    @patch('aks.tuning.time.perf_counter_ns', side_effect=count(1, 1000))
    def test_mixed_budget_composition_estimates_and_replay(self, clock):
        from test_composition_tuning import expression, configurations
        from aks.tuning import _inspect_candidate
        kernel = expression(17, 19, 23)
        rng = np.random.default_rng(44)
        values = {n.attr('name'): rng.normal(size=n.shape).astype('f4') for n in kernel.inputs}
        for backend in ('c', 'llvm'):
            base = configurations(kernel, backend)[0]
            configs = tuple(replace(base, schedule=replace(base.schedule, threads=w)) for w in (2, 4))
            sizes = [_inspect_candidate(c, self.compiler, kernel, self.pool.target, self.pool, values).workspace_bytes
                     for c in configs]
            result = tune_cached(kernel, values, configs, compiler=self.compiler, pool=self.pool,
                reference=kernel.interpret(**values), rtol=2e-4, atol=2e-5,
                environment={'scope':'budget-composition'}, rounds=2, repetitions=1, warmups=1,
                database=TuningDatabase(self.root/(backend+'-composition.sqlite')))
            self.assertEqual([r['workspace_bytes'] for r in result.report['candidates']], sizes)
            self.assertEqual(result.executable.plan.estimate.workers, 2)
            values['a'] *= -.5
            np.testing.assert_allclose(result.call()[0], kernel.interpret(**values)[0], rtol=2e-4, atol=2e-5)


if __name__ == '__main__': unittest.main()
