import ctypes
import gc
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.runtime import Compiler, PreparedCall, NativeExecutable, _native_prepared_call


def legacy_prepared_call(self):
    """Pre-bridge serial replay retained only for matched runtime measurements."""
    with self._claim():
        self._validate()
        pointer = self._workspace_pointer
        if pointer is None:
            pointer = ctypes.c_void_p(self.workspace.ctypes.data)
        result = self.executable._call(self._inputs, self._outputs, self._strides, pointer)
        if result:
            if result >= 0x40000000:
                from aks.assertions import raise_status
                raise_status(self.executable.kernel, result)
            raise RuntimeError(f'kernel returned status {result}')
        return self.outputs


class NativePreparedTests(unittest.TestCase):
    def setUp(self):
        bridge = patch('aks.buffer_guard.prepare_native_serial_dispatch', return_value=None)
        self.bridge = bridge.start()
        self.addCleanup(bridge.stop)
        probe = patch('aks.buffer_guard.prepare_native_target_probe', return_value=None)
        probe.start()
        self.addCleanup(probe.stop)

    def fixture(self):
        executable = SimpleNamespace(kernel=object(), _call=Mock(return_value=0),
            _check_target=Mock(), workspace_bytes=0, metadata={'metadata': {'abi': 2}})
        buffers = [np.arange(7, dtype='f4')], (np.empty(7, 'f4'),), np.empty(0, 'u1')
        return executable, buffers

    def test_replay_reuses_guard_but_keeps_target_and_lock_checks(self):
        executable, buffers = self.fixture()
        guard = Mock()
        with patch('aks.buffer_guard.prepare_native_guard', return_value=guard) as create:
            call = _native_prepared_call(executable, *buffers, object())
        self.assertIs(type(call), PreparedCall)
        create.assert_called_once()
        guard.reset_mock()
        executable._check_target.reset_mock()
        with patch.object(PreparedCall, '_signature', side_effect=AssertionError('rebuilt metadata')):
            self.assertIs(call(), buffers[1])
        guard.assert_called_once_with()
        executable._check_target.assert_called_once_with(None)
        with call._claim():
            with self.assertRaisesRegex(RuntimeError, 'already in use'): call()
        self.assertFalse(call._lock.locked())

    def test_binding_and_guard_failure_release_claim(self):
        executable, buffers = self.fixture()
        with patch('aks.buffer_guard.prepare_native_guard', return_value=Mock()) as create:
            call = _native_prepared_call(executable, *buffers, object())
        for name, value in (('kernel', object()), ('_call', Mock()), ('workspace_bytes', 4)):
            with patch.object(executable, name, value):
                with self.assertRaisesRegex(ValueError, 'binding'): call()
            self.assertFalse(call._lock.locked())
        create.return_value.side_effect = ValueError('metadata')
        with self.assertRaisesRegex(ValueError, 'metadata'): call()
        self.assertFalse(call._lock.locked())
        executable._call.assert_not_called()
        create.return_value.side_effect = None
        call()

    def test_flat_claim_and_native_status_keep_validation_and_recovery(self):
        executable, buffers = self.fixture()
        dispatch = Mock(return_value=0)
        self.bridge.return_value = dispatch
        with patch('aks.buffer_guard.prepare_native_guard', return_value=Mock()):
            call = _native_prepared_call(executable, *buffers, object())
        with patch.object(call, '_claim', side_effect=AssertionError('generator claim')):
            self.assertIs(call(), buffers[1])
        executable._call.assert_not_called()
        dispatch.assert_called_once_with()
        for failure in (KeyboardInterrupt(), ValueError('dispatch failed')):
            dispatch.side_effect = failure
            with self.assertRaises(type(failure)):
                call()
            self.assertFalse(call._lock.locked())
        dispatch.side_effect = None
        dispatch.return_value = 7
        with self.assertRaisesRegex(RuntimeError, 'kernel returned status 7'):
            call()
        self.assertFalse(call._lock.locked())
        dispatch.return_value = 0
        with patch.object(call, '_validate', side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):
                call()
        self.assertFalse(call._lock.locked())
        call()

    def test_bridge_loading_mutations_are_checked_before_publication(self):
        for field in ('buffer', 'binding'):
            executable, buffers = self.fixture()
            def mutate(*args):
                if field == 'buffer':
                    buffers[0][0].shape = (1, 7)
                else:
                    executable.workspace_bytes = 8
            def guard():
                if buffers[0][0].shape != (7,):
                    raise ValueError('metadata')
            self.bridge.side_effect = mutate
            with patch('aks.buffer_guard.prepare_native_guard', return_value=guard):
                with self.assertRaisesRegex(ValueError, 'metadata|binding'):
                    _native_prepared_call(executable, *buffers, object())
            executable._call.assert_not_called()

    def test_changed_buffers_during_support_loading_reject_old_pointers(self):
        executable, buffers = self.fixture()
        def mutate(*args):
            buffers[0][0].shape = (1, 7)
            return Mock()
        with patch('aks.buffer_guard.prepare_native_guard', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, 'metadata'):
                _native_prepared_call(executable, *buffers, object())
        executable._call.assert_not_called()

    def test_array_subclasses_keep_python_prepared_compatibility(self):
        class Array(np.ndarray): pass
        executable, buffers = self.fixture()
        buffers[0][0] = buffers[0][0].view(Array)
        executable._prepare_buffers = Mock(return_value=buffers)
        with patch('aks.buffer_guard.prepare_native_entry'), patch('aks.buffer_guard.prepare_native_guard') as create:
            native = NativeExecutable(executable, object())
            prepared = native.prepare(x=buffers[0][0])
        self.assertIs(type(prepared), PreparedCall)
        create.assert_not_called()
        prepared()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native compiler required')
class NativePreparedExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'native-prepared'
        cls.compiler = Compiler(cache_dir=cls.root / 'cache')

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def executable(self, backend='llvm', engine='scalar'):
        x = input_tensor('x', (17,))
        return self.compiler.build(Kernel('native_prepared', x * 2 + 1), backend=backend,
            schedule=Schedule(matrix_engine=engine, tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32)))

    def test_both_engines_backends_guards_mutations_and_recovery(self):
        from aks.testing import guarded_copy, guarded_empty
        for backend in ('llvm', 'c'):
            for engine in ('scalar', 'sve'):
                executable = self.executable(backend, engine)
                for stride in (1, -2):
                    source = guarded_copy(np.arange(34, dtype='f4')[::stride][:17])
                    output = guarded_empty((17,), 'f4')
                    scratch = guarded_empty((executable.workspace_bytes,), 'u1')
                    call = executable.native(self.compiler).prepare(x=source.array,
                        outputs=(output.array,), workspace=scratch.array)
                    self.assertIs(type(call), PreparedCall)
                    self.assertIsNotNone(call._native_dispatch)
                    for _ in range(2):
                        np.testing.assert_array_equal(call()[0], source.array * 2 + 1)
                        source.check(unchanged=True)
                        output.check()
                        scratch.check()
                    for array in call._buffers:
                        for flag in ('writeable', 'aligned'):
                            old = getattr(array.flags, flag)
                            setattr(array.flags, flag, not old)
                            with self.assertRaisesRegex(ValueError, 'metadata'): call()
                            setattr(array.flags, flag, old)
                            call()
                    source.array.shape = (1, 17)
                    with self.assertRaisesRegex(ValueError, 'metadata'): call()
                    source.array.shape = (17,)
                    original = source.array.dtype
                    source.array.dtype = np.int32
                    with self.assertRaisesRegex(ValueError, 'metadata'): call()
                    source.array.dtype = original
                    call()

    def test_target_callback_mutation_live_requirements_and_binding(self):
        executable = self.executable(engine='sve')
        values, output = np.arange(17, dtype='f4'), np.full(17, -99, 'f4')
        call = executable.native(self.compiler).prepare(x=values, outputs=(output,))
        with patch.object(executable, '_check_target', side_effect=lambda *args: setattr(values, 'shape', (1, 17))):
            with self.assertRaisesRegex(ValueError, 'metadata'): call()
        values.shape = (17,)
        for field, replacement in (('kernel', object()), ('_call', object()), ('workspace_bytes', 4)):
            with patch.object(executable, field, replacement):
                with self.assertRaisesRegex(ValueError, 'binding'): call()
        required = executable.metadata['metadata']['target']
        with patch.dict(required, features=['not-a-real-feature']):
            with self.assertRaisesRegex(ValueError, 'missing capabilities'): call()
        from test_target_query import NativeTargetQueryTests
        probe = NativeTargetQueryTests()
        probe.libc = ctypes.CDLL(None, use_errno=True)
        probe.libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
        probe.libc.prctl.restype = ctypes.c_int
        with probe.lengths(16, 16):
            if required['sve_bits'] != 128:
                with self.assertRaisesRegex(ValueError, 'sve_bits'): call()
        np.testing.assert_array_equal(output, -99)
        np.testing.assert_array_equal(call()[0], values * 2 + 1)

    def test_serial_bridge_empty_descriptors_and_null_rejection(self):
        from aks.ir import as_tensor
        from aks.buffer_guard import _load_module
        for backend in ('llvm', 'c'):
            graph = Kernel('constant_serial_bridge', as_tensor(3., 'f32'))
            executable = self.compiler.build(graph, backend=backend)
            call = executable.native(self.compiler).prepare()
            self.assertEqual(len(call._inputs), 0)
            self.assertEqual(len(call._strides), 0)
            np.testing.assert_array_equal(call()[0], np.float32(3.))
        module = _load_module(self.compiler)
        with self.assertRaisesRegex(ValueError, 'non-null'):
            module.make_serial_dispatch(0, 0, 0, 0, None, ())

    def test_compiler_free_bundle_support_and_buffer_lifetime(self):
        from aks import OperatorBundle, NativeSupport, export_bundle, export_native_support
        executable = self.executable()
        bundle, support = self.root / 'bundle', self.root / 'support'
        export_bundle(executable, bundle)
        export_native_support(support, compiler=self.compiler)
        with patch('subprocess.run', side_effect=AssertionError('compiler-free replay')):
            native = OperatorBundle(bundle).load().native(NativeSupport(support))
            values = np.arange(17, dtype='f4')[::-1]
            call = native.prepare(x=values)
            refs = tuple(weakref.ref(a) for a in call._buffers)
            del values, native
            gc.collect()
            self.assertTrue(all(ref() is not None for ref in refs))
            np.testing.assert_array_equal(call()[0], np.arange(17, dtype='f4')[::-1] * 2 + 1)
            del call
            gc.collect()
            self.assertTrue(all(ref() is None for ref in refs))

    def test_assertion_failure_and_retry(self):
        from aks.assertions import KernelAssertionError, assertion, after
        from aks.ir import as_tensor
        x = input_tensor('x', (17,))
        checked = assertion(as_tensor(0, 'i32'), x.sum() >= 0, 'prepared guard assertion', 'native-prepared')
        graph = Kernel('native_prepared_assert', after(checked, x + 1))
        for backend in ('llvm', 'c'):
            executable = self.compiler.build(graph, backend=backend)
            values = np.full(17, -1, 'f4')
            call = executable.native(self.compiler).prepare(x=values)
            with self.assertRaisesRegex(KernelAssertionError, 'prepared guard assertion'): call()
            values.fill(1)
            np.testing.assert_array_equal(call()[0], 2)

    def test_strided_outputs_and_prepared_pool_sequences(self):
        from aks.pool import NativePool
        for backend in ('llvm', 'c'):
            x = input_tensor('x', (3, 5))
            executable = self.compiler.build(Kernel('native_prepared_strided', x + 1),
                backend=backend, schedule=Schedule(output_layout='strided'))
            native = executable.native(self.compiler)
            values = np.arange(15, dtype='f4').reshape(3, 5)
            storage = np.full((3, 10), -99, 'f4')
            first = native.prepare(x=values, outputs=(storage[:, ::-2],))
            second = native.prepare(x=first.outputs[0])
            with NativePool(2, compiler=self.compiler) as pool:
                for checks in ('python', 'native'):
                    sequence = pool.prepare_sequence([first, second], buffer_checks=checks)
                    np.testing.assert_array_equal(sequence()[-1][0], values + 2)
                    np.testing.assert_array_equal(storage[:, ::2], -99)
                    values.flags.writeable = False
                    with self.assertRaisesRegex(ValueError, 'metadata'): sequence()
                    values.flags.writeable = True
                    sequence()

    def test_exact_call_integration_with_async_loops_timing_and_packing(self):
        from aks import Loop, LoopCall
        from aks.async_runtime import AsyncRuntime
        from aks.native_timing import NativeTimer
        from aks.pool import NativePool
        cpus = sorted(os.sched_getaffinity(0))[:4]
        self.assertEqual(len(cpus), 4)
        executable = self.executable()
        values = np.arange(17, dtype='f4')
        call = executable.native(self.compiler).prepare(x=values)
        self.assertIs(type(call), PreparedCall)
        timer = NativeTimer(self.compiler)
        self.assertGreater(timer.measure(call, 2), 0)
        with NativePool(2, cpus=cpus[2:], compiler=self.compiler) as pool:
            loop = pool.prepare_loop((Loop(0, 2, (LoopCall(call),)),),
                                     buffer_checks='native', dispatch='native')
            loop()
            np.testing.assert_array_equal(call.outputs[0], values * 2 + 1)
            with AsyncRuntime(copy_cpu=cpus[0], compute_cpu=cpus[1]) as runtime:
                runtime.submit(call).wait(10)
                np.testing.assert_array_equal(call.outputs[0], values * 2 + 1)
            a, b = input_tensor('a', (17, 13)), input_tensor('b', (13, 19))
            matrix = self.compiler.build(Kernel('native_prepared_packing', a @ b),
                schedule=Schedule(matrix_engine='sme', tile=(16, 32, 32)))
            native = matrix.native(self.compiler)
            inputs = dict(a=np.ones((17, 13), 'f4'), b=np.ones((13, 19), 'f4'))
            graph = pool.prepare_graph((native.prepare(**inputs), native.prepare(**inputs)))
            self.assertGreater(graph.inspect_preparations().saved_preparation_executions, 0)

    def test_concurrent_claim_and_gil_release(self):
        from concurrent.futures import ThreadPoolExecutor
        from test_native_entry import NativeOrdinaryEntryTests
        fixture = NativeOrdinaryEntryTests()
        fixture.compiler = self.compiler
        native = fixture.probe()
        call = native.prepare(x=np.ones(1, 'f4'))
        handle = native.executable._handle
        for name in ('aks_probe_arm', 'aks_probe_release', 'aks_probe_entered'):
            getattr(handle, name).argtypes = []
            getattr(handle, name).restype = ctypes.c_int
        handle.aks_probe_arm()
        try:
            with ThreadPoolExecutor(max_workers=1) as workers:
                future = workers.submit(call)
                try:
                    self.assertEqual(handle.aks_probe_entered(), 1)
                    with self.assertRaisesRegex(RuntimeError, 'already in use'): call()
                finally:
                    handle.aks_probe_release()
                np.testing.assert_array_equal(future.result(timeout=10)[0], 2)
        finally:
            handle.aks_probe_release()
        self.assertFalse(call._lock.locked())


if __name__ == '__main__': unittest.main()
