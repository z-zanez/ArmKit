"""Actual ready-graph packing overlap and unchanged numerical kernels on LX2."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from aks import (Kernel, OperatorBundle, ProgramBundle, Schedule, export_bundle,
                 export_native_program, export_program, input_tensor)
from aks.pool import NativePool, PoolError
from aks.preparation_dependencies import PreparationGroup
from aks.runtime import Compiler
from aks.testing import guarded_empty
from test_preparation import matrix


def barrier_groups(stages):
    return (PreparationGroup(0, len(stages.producers), ()),
            PreparationGroup(len(stages.producers), len(stages.consumers), (0,)))


def values_for(kernel):
    rng = np.random.default_rng(2031)
    values = {}
    for node in kernel.inputs:
        array = rng.integers(-3, 4, node.shape).astype(node.dtype.numpy_name)
        if node.attr('name') in ('sa', 'sb'): array = (array * .125 + .5).astype('f4')
        values[node.attr('name')] = array[..., ::-1]
    return values


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled LX2 validation')
class NativePreparationOverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = Compiler()
        cls.pool = NativePool(4, compiler=cls.compiler)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temporary.name)) / 'preparation-overlap'
        cls.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temporary.cleanup()

    def test_numerics_replay_guards_and_bundles(self):
        rows = []
        for backend in ('c', 'llvm'):
            for kind, axis, splits in (('f32', 0, 2), ('f32', 1, 1), ('i8', 0, 1),
                                      ('scaled', 1, 1), ('f16', 0, 1), ('bf16', 1, 1)):
                dtype = 'i8' if kind == 'scaled' else kind
                kernel = matrix(dtype, (49, 67, 37), block=(16, 16, 7) if kind == 'scaled' else None)
                schedule = Schedule(matrix_engine='sme', threads=4, task_rows=16, task_axis=axis,
                    shared_packing=True, preparation_splits=splits, output_layout='strided',
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                exe = self.compiler.build(kernel, backend=backend, schedule=schedule, pool=self.pool)
                values = values_for(kernel)
                scratch = guarded_empty((exe.workspace_bytes,), 'u1')
                backing = np.full((49, 134), 89, kernel.outputs[0].dtype.numpy_name)
                call = exe.prepare_launch(**values, workspace=scratch.array, outputs=(backing[:, ::-2],))
                with patch('aks.preparation_dependencies.preparation_groups', barrier_groups):
                    ordinary = self.pool.prepare_graph((call,), policy='ready')
                for mode in ('ctypes', 'native'):
                    ready = self.pool.prepare_graph((call,), policy='ready', dispatch=mode, buffer_checks='native')
                    for _ in range(3):
                        values['a'][...] = -values['a']
                        ordinary()
                        expected = call.outputs[0].copy()
                        call.outputs[0].fill(91)
                        scratch.array.fill(0xC3)
                        ready()
                        np.testing.assert_array_equal(call.outputs[0], expected)
                        np.testing.assert_allclose(expected.astype('f4'), kernel.interpret(**values)[0].astype('f4'),
                                                   rtol=2e-5, atol=2e-5)
                        np.testing.assert_array_equal(backing[:, ::2], 89)
                        scratch.check()
                    with call._guard._claim(), self.assertRaises(RuntimeError): ready()
                    scratch.array.flags.writeable = False
                    with self.assertRaises(ValueError): ready()
                    scratch.array.flags.writeable = True
                name = backend + '-' + kind + '-' + str(axis)
                operator_path = export_bundle(exe, self.root / (name + '-operator'))
                with patch('subprocess.run', side_effect=AssertionError('reload compiled')):
                    loaded = OperatorBundle(operator_path).load(pool=self.pool).prepare_launch(**values)
                    self.pool.prepare_graph((loaded,), policy='ready')()
                np.testing.assert_array_equal(loaded.outputs[0], expected)
                # Repeated calls with the same workspace retain whole-call ordering.
                repeated = self.pool.prepare_graph((call, call), policy='ready')
                repeated()
                np.testing.assert_array_equal(call.outputs[0], expected)
                path = export_program(ready, self.root / (name + '-program'),
                                      bindings=dict(values, result=call.outputs[0]))
                with patch('subprocess.run', side_effect=AssertionError('program reload compiled')):
                    with ProgramBundle(path).prepare(dict(values, result=call.outputs[0]), pool=self.pool) as restored:
                        restored()
                        np.testing.assert_array_equal(call.outputs[0], expected)
                rows.append(dict(backend=backend, kind=kind, axis=axis, splits=splits, replays=6,
                                 workspace_bytes=exe.workspace_bytes, deployment=True))
                print('PREPARATION_OVERLAP_CASE_PASS', name, flush=True)
        (self.root / 'numerics.json').write_text(json.dumps(rows, indent=2) + '\n')

    def test_consumer_advances_before_unrelated_preparation_and_failure_drains(self):
        kernel = matrix('i8', (49, 49, 9))
        exe = self.compiler.build(kernel, schedule=Schedule(matrix_engine='sme', threads=4,
            task_shape=(16, 16), shared_packing=True), pool=self.pool)
        facts = exe._shared[0].plan.to_dict()
        self.assertNotIn('local_preparations', facts)
        self.assertFalse(any(c['task'] == 0 for c in facts['preparations'][-1]['consumers']))
        values = values_for(kernel)
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)
        for mode in ('ctypes', 'native'):
            launch = exe.prepare_launch(**values)
            delayed, advanced = threading.Event(), threading.Event()
            state = dict(mode='normal')
            prepare = launch._batch._groups[0][-1]
            compute = launch._batch._groups[1][0]
            original_prepare, original_compute = prototype(prepare.function), prototype(compute.function)
            def wait_prepare(*args):
                delayed.set()
                if not advanced.wait(5): return 81
                if state['mode'] == 'fail': return 73
                if state['mode'] == 'cancel': self.pool.cancel()
                return original_prepare(*args)
            def early_compute(*args):
                if not delayed.wait(5): return 82
                result = original_compute(*args)
                advanced.set()
                return result
            callbacks = (prototype(wait_prepare), prototype(early_compute))
            prepare.function = ctypes.cast(callbacks[0], ctypes.c_void_p).value
            compute.function = ctypes.cast(callbacks[1], ctypes.c_void_p).value
            # The repeated launch introduces a compact join. It must not start
            # until all first-launch consumers finish, including on failure.
            ready = self.pool.prepare_graph((launch, launch), policy='ready', dispatch=mode)
            for action in ('normal', 'fail', 'normal', 'cancel', 'normal'):
                state['mode'] = action
                delayed.clear()
                advanced.clear()
                launch.outputs[0].fill(-91)
                with self.pool.trace() as capture:
                    if action != 'normal':
                        with self.assertRaises(PoolError) as error: ready()
                        if action == 'fail':
                            self.assertEqual(error.exception.failed_task, len(exe._shared[1]) - 1)
                            self.assertEqual(error.exception.task_status, 73)
                        else:
                            self.assertEqual(error.exception.status, 4)
                        pending_task = facts['preparations'][-1]['consumers'][-1]['task']
                        from aks.partition import partition
                        plan = partition(kernel, exe.schedule)
                        np.testing.assert_array_equal(plan.output_view(launch.outputs[0], plan.tasks[pending_task]), -91)
                    else:
                        ready()
                        np.testing.assert_array_equal(launch.outputs[0], kernel.interpret(**values)[0])
                self.assertTrue(advanced.is_set())
                self.assertFalse(launch._guard._lock.locked())
                self.assertEqual(self.pool._borrowed, 0)
                records = {row['task']: row for row in capture.records}
                self.assertLess(records[len(exe._shared[1])]['started_ns'],
                                records[len(exe._shared[1]) - 1]['finished_ns'])
                if action != 'normal':
                    self.assertTrue(all(index < len(exe.artifact_children) for index in records))
        print('PREPARATION_ACTUAL_OVERLAP_PASS', flush=True)

    def test_c_only_deployment_preserves_ready_dependencies(self):
        from aks.native_program import program_spec
        native = Path(__import__('aks').__file__).parent / 'native'
        headers = self.root / 'headers' / 'aks'
        headers.mkdir(parents=True, exist_ok=True)
        for name in ('program.h', 'deployment.h', 'pool.h'):
            shutil.copyfile(native / name, headers / name)
        probe = self.root / 'consumer'
        command = [self.compiler.identity['compiler'], *self.compiler.toolchain.flags,
            '-std=c11', '-O2', '-pthread', '-I' + str(headers.parent),
            str(Path(__file__).with_name('native_program_probe.c')), '-ldl', '-o', str(probe)]
        compiled = subprocess.run(command, capture_output=True, text=True, timeout=120)
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        environment = dict(os.environ, PATH='/aks-no-python-or-compiler', PYTHONPATH='', PYTHONHOME='')
        rows = []
        for backend in ('c', 'llvm'):
            kernel = matrix('f32', (49, 67, 37))
            from functools import partial
            from aks.shared_launch import lower_shared
            with patch('aks.shared_launch.lower_shared', partial(lower_shared, fuse_private=True)):
                exe = self.compiler.build(kernel, backend=backend, schedule=Schedule(matrix_engine='sme',
                    threads=4, task_rows=16, shared_packing=True), pool=self.pool)
            values = [values_for(kernel), values_for(kernel)]
            calls = [exe.prepare_launch(**v) for v in values]
            x, y = (input_tensor(n, (49, 67)) for n in ('x', 'y'))
            add = self.compiler.build(Kernel('preparation_join', x + y), backend=backend)
            calls.append(add.prepare(x=calls[0].outputs[0], y=calls[1].outputs[0]))
            ready = self.pool.prepare_graph((*calls, calls[0]), policy='ready')
            bindings = {prefix + '_' + n: v for prefix, value in zip(('left', 'right'), values)
                        for n, v in value.items()}
            bindings['result'] = calls[-1].outputs[0]
            bundle = ProgramBundle(export_program(ready, self.root / (backend + '-c-program'), bindings=bindings))
            spec = program_spec(bundle)
            self.assertEqual(len(spec['groups']), 7)
            self.assertFalse(any(not piece['count'] for group in spec['groups'] for piece in group['pieces']))
            with patch.object(Compiler, 'build', side_effect=AssertionError('numerical rebuild')):
                exported = export_native_program(bundle, self.root / (backend + '-c-adapter'), compiler=self.compiler)
            result = subprocess.run([str(probe), str(exported / 'runtime/program.so'), str(exported), 'matrix'],
                                    capture_output=True, text=True, env=environment, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('NATIVE_PROGRAM_C_PASS', result.stdout)
            rows.append(dict(backend=backend, groups=len(spec['groups']), stdout=result.stdout))
            print('PREPARATION_OVERLAP_C_ONLY_PASS', backend, flush=True)
        (self.root / 'c-only.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__': unittest.main()
