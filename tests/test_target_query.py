from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import errno
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import Mock, patch

from aks import Target
import aks.target as target_module
from aks.runtime import Executable


class TargetQueryTests(unittest.TestCase):
    def setUp(self):
        target_module._linux_arm_interface.cache_clear()
        target_module._observed_host_target.cache_clear()
        self.addCleanup(target_module._linux_arm_interface.cache_clear)
        self.addCleanup(target_module._observed_host_target.cache_clear)
        for name,value in [('machine','aarch64'),('system','Linux')]:
            context = patch.object(target_module.platform, name, return_value=value)
            context.start()
            self.addCleanup(context.stop)
        self.libc = Mock()
        self.libc.getauxval.side_effect = lambda key: (1 << 22) if key == 16 else ((1 << 1) | (1 << 23) | (1 << 26) | (1 << 29))
        self.libc.prctl.return_value = 64

    def test_entry_points_and_capabilities_are_initialized_once(self):
        with patch.object(target_module.ctypes, 'CDLL', return_value=self.libc) as load:
            first, second = Target.host(), Target.host()
        self.assertEqual(first, second)
        self.assertIs(first, second)
        load.assert_called_once_with(None, use_errno=True)
        self.assertEqual(self.libc.getauxval.call_count, 2)
        self.assertEqual(self.libc.prctl.call_count, 4)
        self.assertEqual(first.features, ('sme','sme-f32f32','sme-i8i32','sve','sve2'))
        self.assertEqual(self.libc.prctl.argtypes, [ctypes.c_int] + [ctypes.c_ulong]*4)
        self.assertIs(self.libc.prctl.restype, ctypes.c_int)

    def test_lengths_and_flags_are_read_on_every_call(self):
        self.libc.prctl.side_effect = [64 | (1 << 17), 32, 16, 64 | (1 << 17)]
        with patch.object(target_module.ctypes, 'CDLL', return_value=self.libc):
            first, second = Target.host(), Target.host()
        self.assertEqual((first.sve_bits,first.sme_bits),(512,256))
        self.assertEqual((second.sve_bits,second.sme_bits),(128,512))
        self.assertEqual([call.args[0] for call in self.libc.prctl.call_args_list], [51,64,51,64])

    def test_sve_bfloat_capability_is_independent_of_sme_bfloat(self):
        self.libc.getauxval.side_effect = lambda key: (1 << 22) if key == 16 else (1 << 12)
        with patch.object(target_module.ctypes, 'CDLL', return_value=self.libc):
            host = Target.host()
        self.assertEqual(host.features, ('sve', 'sve-bf16'))
        self.assertIsNone(host.sme_bits)

    def test_subclasses_keep_their_constructor_behavior(self):
        class DerivedTarget(Target): pass
        with patch.object(target_module.ctypes,'CDLL',return_value=self.libc):
            first, second = DerivedTarget.host(), DerivedTarget.host()
        self.assertIsInstance(first,DerivedTarget)
        self.assertIsNot(first,second)

    def test_target_value_cache_is_bounded(self):
        factory = target_module._observed_host_target
        for size in range(300): factory((str(size),),None,None)
        self.assertEqual(factory.cache_info().currsize,256)

    def test_query_error_is_not_cached_and_errno_is_preserved(self):
        def query(*args):
            ctypes.set_errno(errno.EPERM)
            return -1
        self.libc.prctl.side_effect = query
        with patch.object(target_module.ctypes, 'CDLL', return_value=self.libc):
            with self.assertRaises(OSError) as error: Target.host()
            self.assertEqual(error.exception.errno, errno.EPERM)
            self.libc.prctl.side_effect = None
            self.libc.prctl.return_value = 32
            self.assertEqual(Target.host().sve_bits,256)
        self.assertEqual(self.libc.getauxval.call_count,2)

    def test_failed_initialization_can_be_retried(self):
        with patch.object(target_module.ctypes,'CDLL',side_effect=[OSError('loader failure'),self.libc]):
            with self.assertRaises(OSError): Target.host()
            self.assertEqual(Target.host().sme_bits,512)

    def test_absent_vector_features_do_not_query_prctl(self):
        self.libc.getauxval.side_effect = None
        self.libc.getauxval.return_value = 0
        with patch.object(target_module.ctypes,'CDLL',return_value=self.libc):
            host = Target.host()
        self.libc.prctl.assert_not_called()
        self.assertEqual(host.features,())
        self.assertIsNone(host.sve_bits)
        self.assertIsNone(host.sme_bits)

    def test_other_platforms_do_not_initialize_linux_probe(self):
        for machine,system in [('x86_64','Linux'),('arm64','Darwin'),('ARM64','Windows')]:
            with patch.object(target_module.platform,'machine',return_value=machine), \
                 patch.object(target_module.platform,'system',return_value=system), \
                 patch.object(target_module.ctypes,'CDLL',side_effect=AssertionError('Linux probe')):
                self.assertEqual(Target.host().triple,f'{machine.lower()}-{system.lower()}')

    def test_thread_local_query_results(self):
        state = threading.local()
        self.libc.prctl.side_effect = lambda *args: state.length
        with patch.object(target_module.ctypes,'CDLL',return_value=self.libc):
            state.length = 64
            Target.host()
            barrier = threading.Barrier(2)
            def worker(length):
                state.length = length
                barrier.wait(timeout=3)
                for _ in range(20):
                    self.assertEqual(Target.host().sve_bits,length*8)
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(worker,[16,32]))
        self.assertEqual(self.libc.getauxval.call_count,2)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1','requires scheduled SME machine')
class NativeTargetQueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.libc = ctypes.CDLL(None,use_errno=True)
        cls.libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong]*4
        cls.libc.prctl.restype = ctypes.c_int
        Target.host().require('sve','sme')

    @contextmanager
    def lengths(self,sve,sme):
        original = [self.libc.prctl(op,0,0,0,0) for op in (51,64)]
        self.assertTrue(all(value > 0 for value in original))
        try:
            for op,length,saved in zip((50,63),(sve,sme),original):
                result = self.libc.prctl(op,length | (saved & ~65535),0,0,0)
                self.assertEqual(result & 65535,length)
            yield
        finally:
            for op,value in zip((50,63),original):
                self.assertEqual(self.libc.prctl(op,value,0,0,0),value)

    def test_real_changes_and_executable_rejection(self):
        original = Target.host()
        executable = Executable.__new__(Executable)
        executable._resolver = None
        executable.metadata = {'metadata': {'target': {'features': ['sve','sme'],
                              'sve_bits': original.sve_bits,'sme_bits':original.sme_bits}}}
        executable._check_target()
        for sve,sme in [(16,32),(32,16),(16,16)]:
            with self.lengths(sve,sme):
                for _ in range(4):
                    current = Target.host()
                    self.assertEqual((current.sve_bits,current.sme_bits),(sve*8,sme*8))
                    if (sve*8,sme*8) != (original.sve_bits,original.sme_bits):
                        with self.assertRaises(ValueError): executable._check_target()
        executable._check_target()
        self.assertEqual(Target.host(),original)

    def test_real_thread_local_lengths(self):
        original = Target.host()
        barrier = threading.Barrier(2)
        def worker(lengths):
            sve,sme = lengths
            with self.lengths(sve,sme):
                barrier.wait(timeout=5)
                for _ in range(50):
                    current = Target.host()
                    self.assertEqual((current.sve_bits,current.sme_bits),(sve*8,sme*8))
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(worker,[(16,32),(32,16)]))
        self.assertEqual(Target.host(),original)

    def test_warm_interface_survives_fork(self):
        result = subprocess.run([sys.executable,str(Path(__file__).with_name('target_query_probe.py'))],
                                check=True,capture_output=True,text=True,timeout=30)
        self.assertIn('TARGET_QUERY_FORK_PASS',result.stdout)


if __name__ == '__main__': unittest.main()
