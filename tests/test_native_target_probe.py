import ctypes
import errno
import os
from pathlib import Path
import tempfile
from concurrent.futures import ThreadPoolExecutor
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.runtime import Compiler, Executable, _NativePreparedValidation
from aks.target import _NativeHostProbe


INITIAL = Target('aarch64-linux-gnu', features=('sve', 'sme'), sve_bits=512, sme_bits=512)


def probe_schedule(engine, target):
    if engine == 'sve':
        return Schedule(matrix_engine=engine, tile=(1, target.sve_bits // 16, 1))
    if engine == 'sme':
        return Schedule(matrix_engine=engine, tile=(target.sme_bits // 32, target.sme_bits // 16, 32))
    return Schedule(matrix_engine=engine)


class NativeTargetProbeTests(unittest.TestCase):
    def test_probe_schedules_are_legal_for_both_arm_engines(self):
        from aks.arm import lower_sve, lower_sme
        a, b = input_tensor('a', (17, 13)), input_tensor('b', (13, 19))
        graph = Kernel('probe_schedule', a @ b)
        for bits in (128, 384, 512, 2048):
            target = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-f32f32'),
                            sve_bits=bits, sme_bits=bits)
            for engine, lower in (('sve', lower_sve), ('sme', lower_sme)):
                lower(graph, probe_schedule(engine, target), target)

    def test_current_lengths_are_queried_but_equal_targets_are_reused(self):
        query = Mock(side_effect=[(512, 256), (128, 512), (512, 256)])
        probe = _NativeHostProbe(query, INITIAL)
        first, second, third = probe(), probe(), probe()
        self.assertEqual((first.sve_bits, first.sme_bits), (512, 256))
        self.assertEqual((second.sve_bits, second.sme_bits), (128, 512))
        self.assertIs(first, third)
        self.assertEqual(query.call_count, 3)

    def test_error_and_invalid_lengths_are_not_cached(self):
        query = Mock(side_effect=[OSError(errno.EPERM, 'cannot query sve vector length'),
                                 (0, 512), (512, 512)])
        probe = _NativeHostProbe(query, INITIAL)
        with self.assertRaises(OSError) as error:
            probe()
        self.assertEqual(error.exception.errno, errno.EPERM)
        with self.assertRaisesRegex(ValueError, 'invalid sve vector length'):
            probe()
        self.assertEqual(probe(), INITIAL)

    def test_custom_host_and_non_arm_hosts_keep_python_path(self):
        for initial in (INITIAL, Target('x86_64-linux')):
            query = Mock(side_effect=AssertionError('unexpected native query'))
            probe = _NativeHostProbe(query, initial)
            with patch.object(Target, 'host', return_value=Target('custom')) as host:
                self.assertEqual(probe(), Target('custom'))
                host.assert_called_once_with()
            if initial.triple != 'aarch64-linux-gnu':
                self.assertEqual(probe(), Target.host())

    def test_preparation_with_custom_host_does_not_capture_fake_capabilities(self):
        from aks.buffer_guard import prepare_native_target_probe
        with patch('aks.buffer_guard._load_module', return_value=Mock()), \
             patch.object(Target, 'host', return_value=INITIAL):
            self.assertIsNone(prepare_native_target_probe(object()))

    def test_live_requirements_supplied_targets_and_callback_fallback(self):
        executable = Executable.__new__(Executable)
        executable._resolver = None
        executable.kernel, executable._call, executable.workspace_bytes = object(), Mock(), 0
        executable.metadata = {'metadata': {}}
        guard, probe = Mock(), Mock(return_value=INITIAL)
        executable._native_host_probe = probe
        validation = _NativePreparedValidation(executable,
            (executable.kernel, executable._call, 0), guard)
        validation()
        probe.assert_not_called()
        requirements = dict(features=['sve'], sve_bits=512)
        executable.metadata['metadata']['target'] = requirements
        validation()
        probe.assert_called_once_with()
        probe.reset_mock()
        validation(INITIAL)
        probe.assert_not_called()
        requirements['features'] = ['unknown-feature']
        guard.reset_mock()
        with self.assertRaisesRegex(ValueError, 'missing capabilities'):
            validation()
        guard.assert_not_called()
        requirements['features'] = ['sve']
        probe.reset_mock()
        with patch.object(executable, '_check_target') as callback:
            validation()
            callback.assert_called_once_with(None)
        probe.assert_not_called()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native tests required')
class NativeTargetProbeExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=Path(cls.temporary.name) / 'cache')

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def length_scope(self):
        from test_target_query import NativeTargetQueryTests
        scope = NativeTargetQueryTests()
        scope.libc = ctypes.CDLL(None, use_errno=True)
        scope.libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
        scope.libc.prctl.restype = ctypes.c_int
        return scope

    def test_live_lengths_match_python_and_stay_thread_local(self):
        from aks.buffer_guard import prepare_native_target_probe
        probe = prepare_native_target_probe(self.compiler)
        self.assertEqual(probe(), Target.host())
        if Target.host().triple != 'aarch64-linux-gnu':
            return
        original = probe()
        barrier = threading.Barrier(2)
        def worker(lengths):
            with self.length_scope().lengths(*lengths):
                barrier.wait(timeout=5)
                for _ in range(30):
                    self.assertEqual(probe(), Target.host())
                    self.assertEqual((probe().sve_bits, probe().sme_bits),
                                     (lengths[0] * 8, lengths[1] * 8))
        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(worker, [(16, 32), (32, 16)]))
        self.assertEqual(probe(), original)

    def test_both_engines_reject_changed_lengths_and_respect_host_overrides(self):
        if Target.host().triple != 'aarch64-linux-gnu':
            self.skipTest('SVE/SME validation requires Arm')
        a, b = input_tensor('a', (17, 13)), input_tensor('b', (13, 19))
        graph = Kernel('native_target_probe', a @ b)
        arrays = dict(a=np.ones((17, 13), 'f4'), b=np.ones((13, 19), 'f4'))
        for backend in ('llvm', 'c'):
            for engine in ('sve', 'sme'):
                executable = self.compiler.build(graph, backend=backend,
                    schedule=probe_schedule(engine, Target.host()))
                call = executable.native(self.compiler).prepare(**arrays)
                self.assertIsNotNone(call.executable._native_host_probe)
                np.testing.assert_array_equal(call()[0], 13.)
                call.outputs[0].fill(-99)
                with self.length_scope().lengths(16, 16):
                    with self.assertRaisesRegex(ValueError, 'bits differs'):
                        call()
                np.testing.assert_array_equal(call.outputs[0], -99)
                with patch.object(Target, 'host', return_value=Target('unavailable')):
                    with self.assertRaisesRegex(ValueError, 'missing capabilities'):
                        call()
                self.assertFalse(call._lock.locked())
                np.testing.assert_array_equal(call()[0], 13.)

    def test_probe_survives_fork(self):
        from aks.buffer_guard import prepare_native_target_probe
        probe = prepare_native_target_probe(self.compiler)
        before = probe()
        pid = os.fork()
        if pid == 0:
            try:
                os._exit(0 if probe() == before == Target.host() else 1)
            except BaseException:
                os._exit(2)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(status, 0)


if __name__ == '__main__':
    unittest.main()
