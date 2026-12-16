"""Complete-program native timing guards and scheduled helper execution."""

import ctypes
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks.native_timing import NativeTimer, _TimingResult
from aks.pool import PoolError, _Result, _Stage, _Task
import test_stages
import test_ready_graph


POOL_RUN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_Task),
                            ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(_Result))
STAGES_RUN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_Stage),
                              ctypes.c_uint64, ctypes.POINTER(_Result))
GRAPH_RUN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Result))


class GraphTimerTests(unittest.TestCase):
    def setUp(self):
        fixture = test_stages.StageTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.pool = fixture, fixture.pool
        self.pool.cpus = (0, 1)
        ready = test_ready_graph.ReadyGraphTests()
        self.addCleanup(ready.doCleanups)
        _, ready_pool, _, _, _ = ready.fixture()
        for name in ('aks_graph_create', 'aks_pool_run_graph', 'aks_graph_destroy'):
            setattr(self.pool._handle, name, getattr(ready_pool._handle, name))
        run, stages, graph = (self.pool._handle.aks_pool_run, self.pool._handle.aks_pool_run_stages,
                              self.pool._handle.aks_pool_run_graph)
        self.pool._handle.aks_pool_run = POOL_RUN(run)
        self.pool._handle.aks_pool_run_stages = STAGES_RUN(
            lambda p, s, n, out: stages(p, tuple(s[i] for i in range(n)), n, out))
        self.pool._handle.aks_pool_run_graph = GRAPH_RUN(
            lambda p, g, out: graph(p, ctypes.c_void_p(g), out))
        self.timer = NativeTimer.__new__(NativeTimer)
        self.timer._handle = SimpleNamespace(aks_time_pool=self.pool_time, aks_time_stages=self.stages_time,
                                            aks_time_graph=self.graph_time)
        self.boundary_calls = []
        self.program = None
        self.x = np.arange(8, dtype='f4')
        self.y, self.z = np.empty_like(self.x), np.empty_like(self.x)
        self.first = fixture.call(self.x, self.y, lambda a, b: np.add(a, 1, out=b))
        self.second = fixture.call(self.y, self.z, lambda a, b: np.multiply(a, 3, out=b))

    def measure(self, program, repetitions=3):
        self.program = program
        return self.timer.measure(program, repetitions)

    def fake_batch(self, kind, run, args, expected, repetitions, output):
        self.boundary_calls.append(kind)
        self.assertTrue(all(lock.locked() for lock in self.program._claim_locks))
        self.assertGreater(self.pool._borrowed, 0)
        result = ctypes.cast(output, ctypes.POINTER(_TimingResult)).contents
        for _ in range(repetitions):
            result.status = run(*args, ctypes.byref(result.pool))
            if result.status: break
            if result.pool.completed != expected: return 3
            result.completed += 1
        result.elapsed_ns = 100 * result.completed + 1
        return 0

    def pool_time(self, run, pool, tasks, count, policy, repetitions, output):
        self.assertEqual(policy, 2)
        return self.fake_batch('sequence', POOL_RUN(run.value), (pool, tasks, count, policy),
                               count, repetitions, output)

    def stages_time(self, run, pool, stages, count, repetitions, output):
        return self.fake_batch('stages', STAGES_RUN(run.value), (pool, stages, count),
                               sum(stages[i].count for i in range(count)), repetitions, output)

    def graph_time(self, run, pool, graph, tasks, repetitions, output):
        self.assertEqual(tasks, len(self.program._tasks))
        return self.fake_batch('ready', GRAPH_RUN(run.value), (pool, graph), tasks, repetitions, output)

    def assert_released(self, program):
        self.assertTrue(all(not lock.locked() for lock in program._claim_locks))
        self.assertEqual(self.pool._borrowed, 0)

    def test_sequence_stages_and_all_graph_policies_execute_complete_program(self):
        programs = [self.pool.prepare_sequence((self.first, self.second)),
                    self.pool.prepare_stages(((self.first,), (), (self.second,)),
                                             policies=('static', 'dynamic', 'caller'))]
        programs += [self.pool.prepare_graph((self.first, self.second), policy=p)
                     for p in ('auto', 'static', 'dynamic', 'caller', 'ready')]
        for program in programs:
            before = len(self.boundary_calls)
            with patch.object(type(program), '__call__', side_effect=AssertionError('Python graph replay')):
                self.assertGreater(self.measure(program, 4), 0)
            self.assertEqual(len(self.boundary_calls), before+1)
            np.testing.assert_array_equal(self.z, (self.x+1)*3)
            self.assert_released(program)
        self.assertEqual(set(self.boundary_calls), {'sequence', 'stages', 'ready'})

    def test_empty_programs_and_repeated_state_are_not_elided(self):
        programs = (self.pool.prepare_sequence(()), self.pool.prepare_stages(()),
                    self.pool.prepare_stages(((), ())), self.pool.prepare_graph(()),
                    self.pool.prepare_graph((), policy='ready'))
        for program in programs:
            self.assertGreater(self.measure(program), 0)
            self.assert_released(program)
        inplace = self.fixture.call(self.x, self.x, lambda a, b: np.add(a, 1, out=b))
        for policy in ('static', 'ready'):
            self.x.fill(0)
            self.measure(self.pool.prepare_graph((inplace,), policy=policy), 5)
            np.testing.assert_array_equal(self.x, 5)

    def test_compact_loop_timer_replays_full_program_and_releases_guards(self):
        from aks import Loop, LoopCall
        from test_loop import install_reference_loop
        state = install_reference_loop(self.pool)
        run = self.pool._handle.aks_pool_run_loop
        self.pool._handle.aks_pool_run_loop = GRAPH_RUN(lambda p, g, out: run(p, ctypes.c_void_p(g), out))

        def time_loop(pointer, pool, loop, tasks, repetitions, output):
            self.assertEqual(tasks, self.program.task_count)
            return self.fake_batch('loop', GRAPH_RUN(pointer.value), (pool, loop), tasks, repetitions, output)
        self.timer._handle.aks_time_loop = time_loop
        program = self.pool.prepare_loop((Loop(0, 4, (LoopCall(self.first), LoopCall(self.second))),))
        with patch.object(type(program), '__call__', side_effect=AssertionError('Python loop replay')):
            self.measure(program, 3)
        np.testing.assert_array_equal(self.z, (self.x+1)*3)
        self.assertEqual(state['submissions'], 3)
        self.assert_released(program)
        failure = self.fixture.call(self.y, self.z, lambda *_: 23)
        program = self.pool.prepare_loop((Loop(0, 7, (LoopCall(self.first), LoopCall(failure))),))
        with self.assertRaises(PoolError) as error: self.measure(program, 2)
        self.assertEqual((error.exception.completed, error.exception.failed_task, error.exception.task_status), (1, 1, 23))
        self.assert_released(program)
        self.x.shape = (2, 4)
        with self.assertRaisesRegex(ValueError, 'metadata'): self.measure(program)
        self.x.shape = (8,)
        self.assert_released(program)

    def test_metadata_parent_and_all_call_locks_checked_before_timer(self):
        program = self.pool.prepare_graph((self.first, self.second), policy='ready')
        parent = np.empty(64, 'u1')
        program._retain_buffer_metadata((parent,))
        parent.shape = (8, 8)
        with self.assertRaisesRegex(ValueError, 'metadata'): self.measure(program)
        parent.shape = (-1,)
        with self.second._claim(), self.assertRaisesRegex(RuntimeError, 'already in use'):
            self.measure(program)
        self.assertFalse(self.boundary_calls)
        self.assert_released(program)
        self.measure(program)
        self.pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): self.measure(program)
        self.assert_released(program)

    def test_target_check_failure_and_fork_release_pool_borrow(self):
        program = self.pool.prepare_graph((self.first, self.second))
        with patch.object(self.second.executable, '_check_target', side_effect=ValueError('target mismatch')):
            with self.assertRaisesRegex(ValueError, 'target mismatch'): self.measure(program)
        self.assert_released(program)
        original = self.pool._pid
        self.pool._pid = -1
        try:
            with self.assertRaises(PoolError): self.measure(program)
        finally: self.pool._pid = original
        self.assertFalse(self.boundary_calls)
        self.assert_released(program)

    def test_task_failure_retains_location_and_releases_program(self):
        failure = self.fixture.call(self.y, self.z, lambda *_: 23)
        for policy in ('static', 'ready'):
            program = self.pool.prepare_graph((self.first, failure), policy=policy)
            with self.assertRaises(PoolError) as error: self.measure(program, 7)
            self.assertEqual((error.exception.completed, error.exception.failed_task, error.exception.task_status),
                             (1, 1, 23))
            self.assert_released(program)

    def test_invalid_helper_results_and_invalid_requests(self):
        program = self.pool.prepare_graph((self.first,), policy='ready')
        for status, completed, elapsed in ((3, 2, 200), (0, 1, 200), (0, 3, 0)):
            def fake(*args):
                result = ctypes.cast(args[-1], ctypes.POINTER(_TimingResult)).contents
                result.completed, result.elapsed_ns = completed, elapsed
                return status
            with patch.object(self.timer._handle, 'aks_time_graph', side_effect=fake):
                with self.assertRaisesRegex(RuntimeError, 'invalid native timing'): self.measure(program)
            self.assert_released(program)
        for count in (0, True, -1, 1.5, 1 << 64):
            with self.assertRaises(ValueError): self.measure(program, count)
        with self.assertRaises(TypeError): self.timer.measure(object(), 1)
        program._buffers = (*program._buffers, object())
        with self.assertRaisesRegex(TypeError, 'NumPy'): self.measure(program)

    def test_every_repetition_includes_shared_preparation(self):
        ready = test_ready_graph.ReadyGraphTests()
        self.addCleanup(ready.doCleanups)
        _, pool, state, executable, launch = ready.fixture()
        stages, graph = pool._handle.aks_pool_run_stages, pool._handle.aks_pool_run_graph
        pool._handle.aks_pool_run_stages = STAGES_RUN(
            lambda p, s, n, out: stages(p, tuple(s[i] for i in range(n)), n, out))
        pool._handle.aks_pool_run_graph = GRAPH_RUN(lambda p, g, out: graph(p, ctypes.c_void_p(g), out))
        self.pool = pool
        roles = ['prepare'] * len(executable._shared[1]) + ['compute'] * len(executable.children)
        programs = [(pool.prepare_sequence((launch, launch)), 2)]
        programs += [(pool.prepare_graph((launch,), policy=p), 1) for p in ('static', 'ready')]
        for program, copies in programs:
            state['events'].clear()
            self.measure(program, 3)
            self.assertEqual([event[0] for event in state['events']], roles * copies * 3)
            self.assert_released(program)
        state['events'].clear()
        state['failure'] = 'prepare'
        with self.assertRaises(PoolError): self.measure(programs[-1][0], 7)
        self.assertTrue(state['events'])
        self.assertTrue(all(event[0] == 'prepare' for event in state['events']))
        self.assert_released(programs[-1][0])

    def test_timer_build_identity_includes_graph_header(self):
        from aks.native_timing import build_timing_library, file_hash
        with tempfile.TemporaryDirectory() as temporary:
            compiler = SimpleNamespace(cache=Path(temporary), identity={'compiler': 'stub-compiler'},
                                       toolchain=SimpleNamespace(flags=()))
            def build(command, **kwargs):
                Path(command[command.index('-o')+1]).write_bytes(b'not-an-executable')
                return SimpleNamespace(returncode=0, stdout='', stderr='')
            with patch('aks.native_timing.subprocess.run', side_effect=build) as compile:
                original = build_timing_library(compiler)
                self.assertEqual(original, build_timing_library(compiler))
                self.assertEqual(compile.call_count, 1)
                manifest = json.loads(original.with_name('artifact.json').read_text())
                self.assertIn('graph_header_sha256', manifest['metadata'])
                with patch('aks.native_timing.file_hash', side_effect=lambda path:
                           'f'*64 if Path(path).name == 'graph.h' else file_hash(path)):
                    changed = build_timing_library(compiler)
                self.assertNotEqual(original, changed)
                self.assertEqual(compile.call_count, 2)

    def test_deployed_program_keeps_public_guards_lock_and_closed_state(self):
        from aks.program_bundle import PreparedProgram
        from aks.runtime import PreparedCall
        graph = self.pool.prepare_graph((self.first, self.second), policy='ready')
        public = self.x.view()
        deployed = PreparedProgram(graph, {'x': public}, {'x': PreparedCall._signature(public)}, (), (), False)
        self.program = graph
        run = self.timer._handle.aks_time_graph
        def guarded(*args):
            self.assertTrue(deployed._lock.locked())
            return run(*args)
        with patch.object(self.timer._handle, 'aks_time_graph', side_effect=guarded), \
             patch.object(PreparedProgram, '__call__', side_effect=AssertionError('Python AOT replay')):
            self.assertGreater(self.timer.measure(deployed, 3), 0)
        np.testing.assert_array_equal(self.z, (self.x+1)*3)
        public.shape = (2, 4)
        with self.assertRaisesRegex(ValueError, 'public buffer metadata'): self.timer.measure(deployed, 1)
        public.shape = (-1,)
        deployed._lock.acquire()
        try:
            with self.assertRaisesRegex(RuntimeError, 'already in use'): self.timer.measure(deployed, 1)
        finally: deployed._lock.release()
        pid = deployed._pid
        deployed._pid = -1
        try:
            with self.assertRaisesRegex(RuntimeError, 'fork'): self.timer.measure(deployed, 1)
        finally: deployed._pid = pid
        with patch.object(self.timer._handle, 'aks_time_graph', side_effect=RuntimeError('helper error')):
            with self.assertRaisesRegex(RuntimeError, 'helper error'): self.timer.measure(deployed, 1)
        self.assertFalse(deployed._lock.locked())
        self.assert_released(graph)
        deployed.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): self.timer.measure(deployed, 1)
        self.assertFalse(deployed._lock.locked())
        self.assert_released(graph)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeGraphTimerTests(unittest.TestCase):
    def test_cpp_helper_checks_counts_errors_and_empty_submissions(self):
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            timer = NativeTimer(Compiler(cache_dir=temporary))
            calls = []
            expected, failure = 3, 0
            def run(pool, graph, result):
                calls.append(1)
                result.contents.completed = expected
                result.contents.failed_task = 2
                result.contents.task_status = 17 if failure else 0
                return failure
            callback = GRAPH_RUN(run)
            for expected, failure, repetitions in ((3, 0, 5), (0, 0, 4), (1, 3, 7)):
                calls.clear()
                result = _TimingResult()
                status = timer._handle.aks_time_graph(callback, 1, 1, expected, repetitions, ctypes.byref(result))
                self.assertEqual(status, 0)
                self.assertEqual(result.status, failure)
                self.assertEqual(len(calls), 1 if failure else repetitions)
                self.assertEqual(result.completed, 0 if failure else repetitions)
                self.assertGreater(result.elapsed_ns, 0)
            expected, failure = 2, 0
            result = _TimingResult()
            self.assertEqual(timer._handle.aks_time_graph(callback, 1, 1, 3, 2, ctypes.byref(result)), 3)
            self.assertEqual(result.completed, 0)
            for args in ((None, 1, 1, 0, 1), (callback, None, 1, 0, 1),
                         (callback, 1, None, 0, 1), (callback, 1, 1, 0, 0)):
                self.assertEqual(timer._handle.aks_time_graph(*args, ctypes.byref(_TimingResult())), 1)

    def test_actual_programs_dependent_outputs_empty_and_inplace(self):
        from aks import CpuTopology, Kernel, input_tensor
        from aks.pool import NativePool
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=temporary)
            timer = NativeTimer(compiler)
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    x = np.arange(17, dtype='f4')
                    node = input_tensor('x', x.shape)
                    exe = compiler.build(Kernel('timed_add', node+1), backend=backend)
                    first = exe.prepare(x=x)
                    second = exe.prepare(x=first.outputs[0])
                    programs = [pool.prepare_sequence((first, second)),
                                pool.prepare_stages(((first,), (), (second,))),
                                pool.prepare_sequence(()), pool.prepare_stages(())]
                    programs += [pool.prepare_graph((first, second), policy=p)
                                 for p in ('auto', 'static', 'dynamic', 'caller', 'ready')]
                    programs += [pool.prepare_graph((), policy=p) for p in ('static', 'ready')]
                    for program in programs:
                        self.assertGreater(timer.measure(program, 5), 0)
                        if program.outputs: np.testing.assert_array_equal(second.outputs[0], x+2)
                    inplace = exe.prepare(x=x, outputs=(x,))
                    for policy in ('static', 'ready'):
                        x.fill(0)
                        self.assertGreater(timer.measure(pool.prepare_graph((inplace,), policy=policy), 7), 0)
                        np.testing.assert_array_equal(x, 7)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME environment')
class NativeGroupedTimerTests(unittest.TestCase):
    def test_heterogeneous_shared_preparation_and_parent_guards(self):
        from aks import CpuTopology, ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from test_group import native_fixture
        from test_sme_batch import reference
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'group-timing'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler(cache_dir=root/'kernels')
            timer = NativeTimer(compiler)
            evidence = dict(timer=timer.evidence, measurements=[], performance_qualified=False)
            with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
                group, arrays, schedules = native_fixture()
                for backend in ('llvm', 'c'):
                    executable = compiler.build_group(group, pool=pool, backend=backend, schedules=schedules)
                    workspace = np.empty(executable.workspace_bytes, 'u1')
                    for policy in ('auto', 'static', 'dynamic', 'caller', 'ready'):
                        program = executable.prepare(arrays, workspace=workspace, policy=policy,
                                                      buffer_checks='native', dispatch='native')
                        value = timer.measure(program, 5)
                        self.assertGreater(value, 0)
                        for outputs, inputs in zip(program.outputs, arrays):
                            np.testing.assert_allclose(outputs[0], reference(**inputs), rtol=3e-4, atol=3e-4)
                        workspace.shape = (1, workspace.size)
                        with self.assertRaisesRegex(ValueError, 'metadata'): timer.measure(program, 2)
                        workspace.shape = (-1,)
                        evidence['measurements'].append(dict(backend=backend, policy=policy,
                            repetitions=5, nanoseconds=value, task_count=len(program._tasks)))
                        if policy in ('static', 'ready'):
                            bindings = {f'g{i}_{name}': a for i, values in enumerate(arrays)
                                        for name, a in values.items()}
                            bindings.update({f'g{i}_out': out[0] for i, out in enumerate(program.outputs)})
                            directory = export_program(program, root/f'{backend}-{policy}-aot', bindings=bindings)
                            with patch('aks.runtime.Compiler.build', side_effect=AssertionError('AOT build')), \
                                 patch('subprocess.run', side_effect=AssertionError('AOT subprocess')):
                                with ProgramBundle(directory).prepare(bindings, pool=pool) as loaded:
                                    duration = timer.measure(loaded, 5)
                                    self.assertGreater(duration, 0)
                                    for output, inputs in zip(loaded.outputs, arrays):
                                        np.testing.assert_allclose(output[0], reference(**inputs), rtol=3e-4, atol=3e-4)
                            evidence['measurements'].append(dict(backend=backend, policy=policy,
                                repetitions=5, nanoseconds=duration, aot=True, compiler_disabled=True))
            (root/'measurements.json').write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__': unittest.main()
