"""Scheduled verification of public, guarded shared-packing launches."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.native_timing import NativeTimer
from aks.pool import NativePool, PoolError
from aks.runtime import Compiler, file_hash
from test_preparation import matrix


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class SharedNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = Compiler()
        cls.pool = NativePool(4, compiler=cls.compiler)
        cls.timer = NativeTimer(cls.compiler)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'shared-launch'
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.records = []

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temp.cleanup()

    def execute_case(self, dtype, axis, backend, *, scaled=False, shape=(33, 65, 19)):
        graph = matrix(dtype, shape=shape, block=(16, 16, 7) if scaled else None, epilogue=scaled)
        schedule = Schedule(matrix_engine='sme', threads=4, task_rows=16, task_axis=axis,
            shared_packing=True, output_layout='strided', workspace_reuse=True,
            bf16_mode='sme-standard' if dtype == 'bf16' else 'strict',
            task_policy=('static', 'dynamic')[axis])
        executable = self.compiler.build(graph, backend=backend, schedule=schedule, pool=self.pool)
        estimate = self.compiler.inspect(graph, backend=backend, schedule=schedule, target=self.pool.target)
        self.assertEqual(estimate.workspace_bytes, executable.workspace_bytes)
        rng = np.random.default_rng(1941)
        arrays = {}
        for node in graph.inputs:
            data = rng.integers(-3, 4, size=node.shape).astype(node.dtype.numpy_name)
            if node.attr('name') in ('sa', 'sb'): data = (data * .125 + .5).astype('f4')
            # Force conditional FP32 preparation and exercise signed strides.
            arrays[node.attr('name')] = data[..., ::-1]
        node = graph.outputs[0]
        backing = np.full((node.shape[0], node.shape[1]*2), 83, dtype=node.dtype.numpy_name)
        output = backing[:, ::-2]
        raw = np.full(executable.workspace_bytes + 128, 0xA5, np.uint8)
        workspace = raw[64:-64]
        modes = []
        for checks, dispatch in (('python', 'ctypes'), ('native', 'native')):
            call = executable.prepare_launch(**arrays, outputs=(output,), workspace=workspace,
                                             buffer_checks=checks, dispatch=dispatch)
            for _ in range(2):
                arrays['a'][...] = -arrays['a']
                expected = graph.interpret(**arrays)[0]
                workspace.fill(0xCD)
                output.fill(83)
                call()
                np.testing.assert_allclose(output.astype('f4'), expected.astype('f4'), rtol=2e-5, atol=2e-5)
            self.assertGreater(self.timer.measure(call, 3), 0)
            np.testing.assert_allclose(output.astype('f4'), expected.astype('f4'), rtol=2e-5, atol=2e-5)
            np.testing.assert_array_equal(backing[:, ::2], 83)
            np.testing.assert_array_equal(raw[:64], 0xA5)
            np.testing.assert_array_equal(raw[-64:], 0xA5)
            with call._guard._claim():
                with self.assertRaises(RuntimeError): call()
                with self.assertRaises(RuntimeError): self.timer.measure(call, 1)
            workspace.flags.writeable = False
            with self.assertRaises(ValueError): call()
            workspace.flags.writeable = True
            modes.append(dict(checks=checks, dispatch=dispatch, replays=2, timed_repetitions=3))
        with self.assertRaises(ValueError): executable.prepare(**arrays, outputs=(arrays['a'],))
        binaries = [dict(path=str(child.library), sha256=file_hash(child.library), metadata=child.metadata)
                    for child in executable.artifact_children]
        self.records.append(dict(dtype=dtype, axis=axis, backend=backend, scaled=scaled, shape=shape,
            kernel=graph.to_dict(), schedule=schedule.to_dict(), plan=executable.metadata['preparation_plan'],
            modes=modes, binaries=binaries, estimate=estimate.to_dict(), timer=self.timer.evidence))
        (self.root / 'cases.json').write_text(json.dumps(self.records, indent=2))

    def test_types_axes_and_entry_modes(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for axis in (0, 1):
                for backend in ('c', 'llvm'):
                    with self.subTest(dtype=dtype, axis=axis, backend=backend):
                        self.execute_case(dtype, axis, backend)

    def test_scales_and_empty_cases(self):
        for backend in ('c', 'llvm'):
            for axis in (0, 1): self.execute_case('i8', axis, backend, scaled=True)
            for shape in ((0, 9, 7), (7, 0, 9), (7, 9, 0)):
                self.execute_case('i8', 0, backend, shape=shape)

    def test_failure_barrier_timer_repreparation_and_concurrent_buffers(self):
        graph = matrix('i8', shape=(17, 9, 5))
        schedule = Schedule(matrix_engine='sme', threads=4, task_rows=16,
                            shared_packing=True, task_policy='caller')
        executable = self.compiler.build(graph, schedule=schedule, pool=self.pool)
        plans = [executable.prepare(a=np.full((17, 5), i, 'i1'), b=np.ones((5, 9), 'i1')) for i in range(4)]
        def run(i):
            for _ in range(3): np.testing.assert_array_equal(plans[i]()[0], i * 5)
        with ThreadPoolExecutor(max_workers=4) as workers: list(workers.map(run, range(4)))
        call = plans[1]
        descriptor = call._batch._groups[0][0]
        original = descriptor.function
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)
        fail = prototype(lambda *_: 23)
        descriptor.function = ctypes.cast(fail, ctypes.c_void_p).value
        call.outputs[0].fill(-99)
        try:
            with self.assertRaises(PoolError): call()
            with self.assertRaises(PoolError): self.timer.measure(call, 2)
            np.testing.assert_array_equal(call.outputs[0], -99)
            self.assertFalse(call._guard._lock.locked())
            self.assertEqual(self.pool._borrowed, 0)
        finally:
            descriptor.function = original
        count = []
        function = prototype(original)
        def observe(*args):
            count.append(1)
            return function(*args)
        observer = prototype(observe)
        descriptor.function = ctypes.cast(observer, ctypes.c_void_p).value
        try:
            self.assertGreater(self.timer.measure(call, 5), 0)
            self.assertEqual(len(count), 5)
        finally:
            descriptor.function = original
        np.testing.assert_array_equal(call()[0], 5)
        x = input_tensor('x', (17,))
        serial = self.compiler.build(Kernel('timer_serial_regression', x + 1))
        single = serial.prepare(x=np.ones(17, 'f4'))
        self.assertGreater(self.timer.measure(single, 3), 0)
        np.testing.assert_array_equal(single.outputs[0], 2)
        ordinary = self.compiler.build(Kernel('timer_pool_regression', x + 1),
            schedule=Schedule(threads=4), pool=self.pool)
        flat = ordinary.prepare_launch(x=np.ones(17, 'f4'))
        self.assertGreater(self.timer.measure(flat, 3), 0)
        np.testing.assert_array_equal(flat.outputs[0], 2)
        (self.root / 'lifetime.json').write_text(json.dumps(dict(status='passed', concurrent_calls=12,
            failure_blocks_consumers=True, timed_preparations=5, serial_timer=True, flat_pool_timer=True)))
