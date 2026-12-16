import ctypes
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Schedule
from aks.bundle import export_bundle, _requirements
from aks.parallel import PreparedLaunch, build_parallel
from aks.pool import NativePool, PoolError, _Result
from aks.runtime import Compiler, Executable
from aks.shared_launch import lower_shared
from test_preparation import matrix, TARGET


class SharedLaunchTests(unittest.TestCase):
    def fixture(self, policy='dynamic', **launch_options):
        compiler = Compiler.__new__(Compiler)
        compiler.identity = dict(triple='aarch64-linux-gnu', version='BiSheng LLVM 17.0.6', compiler='fixture')
        pool = NativePool.__new__(NativePool)
        pool._pid, pool._pointer = os.getpid(), ctypes.c_void_p(1)
        pool._condition, pool._borrowed, pool._closing = threading.Condition(), 0, False
        pool.target, pool.compiler, pool.cpus = TARGET, compiler, (0, 1)
        state = dict(events=[], failure=None, raised=False)
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)

        class Binary:
            def __init__(self, spec, library, metadata):
                self.kernel, self.library, self.metadata = spec.program.kernel, Path(library), metadata
                self.workspace_bytes = spec.program.workspace_bytes
                self._check_target = lambda current=None: None
                def call(inputs, outputs, strides, workspace):
                    state['events'].append((spec.role, spec.task, spec.region))
                    return 23 if state['failure'] == spec.role else 0
                self._call = prototype(call)

        def run(pointer, stages, count, result):
            if state['raised']: raise KeyboardInterrupt()
            out = ctypes.cast(result, ctypes.POINTER(_Result)).contents
            out.completed, out.failed_task, out.task_status = 0, (1 << 64)-1, 0
            for stage in stages:
                for i in range(stage.count):
                    task = stage.tasks[i]
                    status = prototype(task.function)(task.inputs, task.outputs, task.strides, task.workspace)
                    if status:
                        out.failed_task, out.task_status = out.completed, status
                        return 3
                    out.completed += 1
            return 0

        pool._handle = SimpleNamespace(aks_pool_run_stages=run, aks_pool_destroy=lambda _: 0)
        self.addCleanup(pool.close)
        graph = matrix('i8', shape=(33, 17, 9))
        schedule = Schedule(matrix_engine='sme', threads=2, task_rows=16, shared_packing=True, task_policy=policy)
        with patch.object(compiler, '_build_artifact', side_effect=lambda s, b, m: ('fixture.so', {'metadata': m})), \
             patch('aks.shared_launch._StageBinary', Binary):
            executable = build_parallel(compiler, graph, 'c', schedule, TARGET, pool)
        arrays = dict(a=np.ones((33, 9), np.int8), b=np.ones((9, 17), np.int8))
        launch = executable.prepare_launch(**arrays, **launch_options)
        return pool, state, executable, launch

    def test_opt_in_schedule_and_default_serialization(self):
        self.assertNotIn('shared_packing', Schedule().to_dict())
        for options in ({}, dict(threads=2), dict(threads=1, matrix_engine='sme')):
            with self.assertRaises(ValueError): Schedule(shared_packing=True, **options)
        with self.assertRaises(ValueError): Schedule(shared_packing=1)
        schedule = Schedule(shared_packing=True, matrix_engine='sme', threads=2)
        self.assertEqual(Schedule(**schedule.to_dict()), schedule)
        self.assertFalse(schedule.child_schedule().shared_packing)

    def test_prepare_replays_producers_before_every_consumer(self):
        for policy in ('static', 'dynamic', 'caller'):
            pool, state, executable, launch = self.fixture(policy)
            self.assertIsInstance(launch, PreparedLaunch)
            self.assertTrue(executable.metadata['preparation_plan']['execution_enabled'])
            for _ in range(3):
                state['events'].clear()
                launch.inputs[0][:] += 1
                self.assertIs(launch(), launch.outputs)
                roles = [row[0] for row in state['events']]
                self.assertEqual(roles, ['prepare'] * len(executable._shared[1]) + ['compute'] * len(executable.children))
            call = executable.prepare(**dict(zip(('a', 'b'), launch.inputs)))
            self.assertIsInstance(call, PreparedLaunch)
            self.assertFalse(hasattr(call, 'tasks'))
            self.assertFalse(hasattr(executable.children[0], 'prepare'))
            self.assertEqual(pool._borrowed, 0)

    def test_failure_stops_before_consumers_and_releases_claim(self):
        pool, state, executable, launch = self.fixture()
        state['failure'] = 'prepare'
        with self.assertRaises(PoolError) as caught: launch()
        self.assertEqual(caught.exception.task_status, 23)
        self.assertFalse(any(row[0] == 'compute' for row in state['events']))
        self.assertFalse(launch._guard._lock.locked())
        self.assertEqual(pool._borrowed, 0)
        state['failure'] = None
        launch()
        state['raised'] = True
        with self.assertRaises(KeyboardInterrupt): launch()
        self.assertFalse(launch._guard._lock.locked())
        self.assertEqual(pool._borrowed, 0)

    def test_metadata_alias_and_closed_pool_guards(self):
        pool, state, executable, launch = self.fixture()
        with launch._guard._claim():
            with self.assertRaises(RuntimeError): launch()
        launch.inputs[0].shape = (9, 33)
        with self.assertRaises(ValueError): launch()
        launch.inputs[0].shape = (33, 9)
        with self.assertRaises(ValueError):
            executable.prepare(a=launch.inputs[0], b=launch.inputs[1], workspace=launch.inputs[0])
        self.assertFalse(state['events'])
        pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): launch()

    def test_inspection_matches_shared_capacity_without_compilation(self):
        _, _, executable, _ = self.fixture()
        compiler = Compiler.__new__(Compiler)
        compiler.identity = dict(triple='aarch64-linux-gnu', version='BiSheng LLVM 17.0.6', compiler='fixture')
        with patch('subprocess.run', side_effect=AssertionError('compiled during inspection')):
            estimate = compiler.inspect(executable.kernel, schedule=executable.schedule, target=TARGET)
        self.assertEqual(estimate.workspace_bytes, executable.workspace_bytes)
        self.assertEqual(estimate.task_count, len(executable.artifact_children))
        self.assertGreater(estimate.source_bytes, 0)

    def test_isolated_stages_reject(self):
        _, _, executable, _ = self.fixture()
        metadata = executable.children[0].metadata
        with self.assertRaisesRegex(ValueError, 'standalone'):
            Executable(executable.kernel, 'nonexistent.so', metadata)
        with self.assertRaisesRegex(ValueError, 'staged bundle'):
            _requirements(metadata['metadata'])

    def test_native_dispatch_receives_all_stages_and_parent_guard(self):
        pool, state, executable, original = self.fixture()
        calls = []
        def guard(compiler, buffers):
            snapshots = tuple(PreparedCall._signature(a) for a in buffers)
            def validate():
                if snapshots != tuple(PreparedCall._signature(a) for a in buffers):
                    raise ValueError('changed metadata')
            return validate
        def dispatch(compiler, owner, descriptors, retained, *, staged):
            self.assertTrue(staged)
            self.assertEqual(len(descriptors), 2)
            def invoke():
                self.assertTrue(retained[0]._lock.locked())
                self.assertGreater(owner._borrowed, 0)
                calls.append(1)
                result = _Result()
                status = owner._handle.aks_pool_run_stages(owner._pointer, descriptors, len(descriptors), ctypes.byref(result))
                return (status, result.completed, result.failed_task, result.task_status) if status else None
            return (invoke,) * 3
        from aks.runtime import PreparedCall
        with patch('aks.buffer_guard.prepare_native_guard', side_effect=guard), \
             patch('aks.buffer_guard.prepare_native_dispatch', side_effect=dispatch):
            launch = executable.prepare_launch(a=original.inputs[0], b=original.inputs[1],
                                               buffer_checks='native', dispatch='native')
        launch()
        self.assertEqual(len(calls), 1)
        launch.inputs[0].shape = (9, 33)
        with self.assertRaises(ValueError): launch()
        self.assertEqual(len(calls), 1)
        self.assertEqual(pool._borrowed, 0)

    def test_staged_timer_holds_guards_and_rejects_partial_batches(self):
        from aks.native_timing import NativeTimer, _TimingResult
        from aks.pool import _Stage
        pool, _, executable, call = self.fixture()
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_Stage),
                                     ctypes.c_uint64, ctypes.POINTER(_Result))
        pool._handle.aks_pool_run_stages = prototype(lambda *_: 0)
        timer = NativeTimer.__new__(NativeTimer)
        def measure(run, pointer, stages, count, repetitions, result):
            self.assertTrue(call._guard._lock.locked())
            self.assertGreater(pool._borrowed, 0)
            self.assertEqual(count, 2)
            self.assertEqual(stages[0].count, len(executable._shared[1]))
            output = ctypes.cast(result, ctypes.POINTER(_TimingResult)).contents
            output.elapsed_ns, output.completed = 1200, repetitions
            return 0
        timer._handle = SimpleNamespace(aks_time_stages=measure)
        self.assertEqual(timer.measure(call, 3), 400)
        timer._handle.aks_time_stages = lambda *_: 0
        with self.assertRaisesRegex(RuntimeError, 'invalid native timing'):
            timer.measure(call, 3)
        self.assertFalse(call._guard._lock.locked())
        self.assertEqual(pool._borrowed, 0)

    def tensor_fixture(self):
        from aks.torch_native import NativeTorchRuntime
        from aks.pool import _Task, _Stage
        pool, _, executable, _ = self.fixture()
        runtime = NativeTorchRuntime.__new__(NativeTorchRuntime)
        runtime._check_process = lambda: None
        pool._handle.aks_pool_run_stages = ctypes.CFUNCTYPE(ctypes.c_int)(lambda: 0)
        layout = lambda kind: [ctypes.sizeof(kind), *[getattr(kind,n).offset for n,_ in kind._fields_]]
        runtime._module = SimpleNamespace(pool_layout=lambda: layout(_Task) + layout(_Result),
            stage_layout=lambda: layout(_Stage), make_entry=lambda spec, owner: spec)
        return runtime, pool, executable

    def test_native_tensor_binds_all_stages_and_shared_workspace(self):
        runtime, pool, executable = self.tensor_fixture()
        entry = runtime.bind(executable)
        spec = entry.capsule
        self.assertEqual(spec['stages'], [len(executable._shared[1]), len(executable.children)])
        self.assertEqual(len(spec['tasks']), len(executable.artifact_children))
        self.assertEqual(spec['run'], 0)
        self.assertNotEqual(spec['run_stages'], 0)
        self.assertTrue(all(t['workspace'] == 0 for t in spec['tasks']))
        self.assertEqual([t['function'] for t in spec['tasks']],
            [ctypes.cast(c._call, ctypes.c_void_p).value for c in executable.artifact_children])

    def test_native_tensor_rejects_stage_abi_before_binding(self):
        runtime, _, executable = self.tensor_fixture()
        runtime._module.stage_layout = lambda: []
        with self.assertRaisesRegex(RuntimeError, 'stage ABI'):
            runtime.bind(executable)

    def test_native_tensor_borrow_covers_call_and_failure(self):
        runtime, pool, executable = self.tensor_fixture()
        entry = runtime.bind(executable)
        def invoke(*args):
            self.assertEqual(pool._borrowed, 1)
            raise RuntimeError('stage failure')
        runtime._module.call = invoke
        with self.assertRaisesRegex(RuntimeError, 'stage failure'): entry((), None)
        self.assertEqual(pool._borrowed, 0)
        pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): entry((), None)
