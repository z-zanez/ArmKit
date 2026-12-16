import gc
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.buffer_guard import prepare_native_guard
from aks.pool import NativePool


class BufferGuardTests(unittest.TestCase):
    def test_explicit_policy_rejected_before_preparation(self):
        from test_prepared_batch import PreparedBatchTests
        fixture = PreparedBatchTests()
        pool, state = fixture.pool()
        self.addCleanup(fixture.doCleanups)
        for method in (pool.prepare, pool.prepare_sequence, pool.prepare_stages):
            with self.assertRaisesRegex(ValueError, 'buffer_checks'): method([], buffer_checks='unchecked')
        self.assertEqual(state['runs'], [])

    def test_native_requires_supported_runtime_and_compiler(self):
        with patch('aks.buffer_guard.platform.system', return_value='Windows'):
            with self.assertRaises(NotImplementedError): prepare_native_guard(None, ())
        with patch('aks.buffer_guard.platform.system', return_value='Linux'):
            with self.assertRaisesRegex(ValueError, 'compiler'): prepare_native_guard(None, ())

    def test_subclasses_rejected_before_build(self):
        class Array(np.ndarray): pass
        with patch('aks.buffer_guard.platform.system', return_value='Linux'):
            with self.assertRaisesRegex(TypeError, 'plain numpy'):
                prepare_native_guard(object(), (np.ones(4).view(Array),))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeBufferGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=cls.temp.name)
        cls.pool = NativePool(2, compiler=cls.compiler)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temp.cleanup()

    def test_metadata_mutations_and_recovery(self):
        value = np.arange(32, dtype=np.float32)
        check = prepare_native_guard(self.compiler, (value,))
        check()
        for name, changed in (('writeable', False), ('aligned', False)):
            setattr(value.flags, name, changed)
            with self.assertRaisesRegex(ValueError, 'metadata'): check()
            setattr(value.flags, name, True)
            check()
        value.shape = (4, 8)
        with self.assertRaises(ValueError): check()
        value.shape = (32,)
        value.dtype = np.int32
        with self.assertRaises(ValueError): check()
        value.dtype = np.float32
        value[:] = 7
        check()
        strided = np.arange(32, dtype=np.float32)
        check_strides = prepare_native_guard(self.compiler, (strided,))
        strided.strides = (0,)
        with self.assertRaises(ValueError): check_strides()
        value.resize(64, refcheck=False)
        with self.assertRaises(ValueError): check()

    def test_generator_retains_every_buffer(self):
        values = [np.ones(8, np.float32) for _ in range(3)]
        check = prepare_native_guard(self.compiler, (value for value in values))
        for value in values:
            value.flags.writeable = False
            with self.assertRaises(ValueError): check()
            value.flags.writeable = True
            check()

    def test_child_can_prepare_without_inheriting_module_lock(self):
        import aks.buffer_guard as module
        import signal
        values = np.ones(8, np.float32)
        prepare_native_guard(self.compiler, (values,))()
        with module._lock:
            child = os.fork()
            if child == 0:
                signal.alarm(5)
                try:
                    prepare_native_guard(self.compiler, (values,))()
                    os._exit(0)
                except BaseException:
                    os._exit(1)
            _, status = os.waitpid(child, 0)
        self.assertTrue(os.WIFEXITED(status))
        self.assertEqual(os.WEXITSTATUS(status), 0)

    def test_dtype_byteorder_and_structured_metadata(self):
        for dtype in (np.float32, [('x', 'f4'), ('y', 'i4')]):
            value = np.zeros(4, dtype=dtype)
            check = prepare_native_guard(self.compiler, (value,))
            original = value.dtype
            value.dtype = original.newbyteorder('S')
            with self.assertRaises(ValueError): check()
            value.dtype = original
            check()
        value = np.zeros(4, dtype=[('x', 'f4'), ('y', 'i4')])
        check = prepare_native_guard(self.compiler, (value,))
        value.dtype = [('x', 'i4'), ('y', 'f4')]
        with self.assertRaises(ValueError): check()

    def test_layouts_empty_scalar_lifetime_and_cache(self):
        base = np.arange(64, dtype=np.float32).reshape(8, 8)
        readonly = base.copy()
        readonly.flags.writeable = False
        unaligned = np.ndarray((8,), dtype=np.float32, buffer=np.zeros(33, np.uint8), offset=1)
        arrays = (base, base.T, base[::-1], base[:0], readonly, unaligned, np.array(3, np.float32))
        check = prepare_native_guard(self.compiler, arrays)
        check()
        prepare_native_guard(self.compiler, ())()
        with patch('aks.buffer_guard.subprocess.run', side_effect=AssertionError('recompiled')):
            prepare_native_guard(self.compiler, arrays)()
        ref = weakref.ref(base)
        del arrays, base
        gc.collect()
        self.assertIsNotNone(ref())
        check()
        del check
        gc.collect()
        self.assertIsNone(ref())

    def test_batch_sequence_stages_and_safe_failure(self):
        x = input_tensor('x', (17,))
        for backend in ('llvm', 'c'):
            executable = self.compiler.build(Kernel('native_guard_add', x + 1), backend=backend)
            value = np.arange(17, dtype=np.float32)
            first = executable.prepare(x=value)
            second = executable.prepare(x=first.outputs[0])
            plans = (self.pool.prepare([first], buffer_checks='native'),
                self.pool.prepare_sequence([first, second], buffer_checks='native'),
                self.pool.prepare_stages([[first], [second]], buffer_checks='native'))
            for plan in plans:
                self.assertEqual(plan.buffer_checks, 'native')
                with self.assertRaises(AttributeError): plan.buffer_checks = 'python'
                for step in range(3):
                    value[:] = step
                    result = plan()[-1][0]
                    np.testing.assert_array_equal(result, step + (1 if len(plan.calls) == 1 else 2))
                first.outputs[0][:] = -99
                value.shape = (1, 17)
                with self.assertRaisesRegex(ValueError, 'metadata'): plan()
                np.testing.assert_array_equal(first.outputs[0], -99)
                self.assertTrue(all(not lock.locked() for lock in plan._claim_locks))
                value.shape = (17,)
                with first._claim():
                    with self.assertRaises(RuntimeError): plan()
                plan()

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires SME')
    def test_native_guard_small_gemm_and_target_checks(self):
        a, b = input_tensor('a', (17, 13)), input_tensor('b', (13, 19))
        for backend in ('llvm', 'c'):
            executable = self.compiler.build(Kernel('guard_gemm', a @ b), backend=backend,
                schedule=Schedule(matrix_engine='sme', tile=(16, 32, 32)))
            av = np.arange(221, dtype=np.float32).reshape(17, 13) / 100
            bv = np.arange(247, dtype=np.float32).reshape(13, 19) / 100
            call = executable.prepare(a=av, b=bv)
            sequence = self.pool.prepare_sequence([call], buffer_checks='native')
            with patch.object(executable, '_check_target', side_effect=ValueError('wrong target')):
                with self.assertRaisesRegex(ValueError, 'wrong target'): sequence()
            sequence()
            np.testing.assert_allclose(call.outputs[0], av.astype(np.float64) @ bv.astype(np.float64), rtol=1e-5)


if __name__ == '__main__': unittest.main()
