import ctypes
import os
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor, export_bundle, load_bundle
from aks.pool import NativePool


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME machine')
class CallerStateTests(unittest.TestCase):
    def test_vectors_affinity_and_bundle(self):
        from aks.runtime import Compiler
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
        libc.prctl.restype = ctypes.c_int
        original = [libc.prctl(get, 0, 0, 0, 0) for get in (51, 64)]
        self.assertTrue(all(value > 0 for value in original))
        affinity = os.sched_getaffinity(0)
        with tempfile.TemporaryDirectory() as temp:
            compiler = Compiler(cache_dir=temp + '/cache')
            with NativePool(2, compiler=compiler) as pool:
                for backend in ('llvm', 'c'):
                    for engine, dtype in (('sve', 'f32'), ('sme', 'f32'), ('sme', 'i8')):
                        a, b = input_tensor('a', (17, 13), dtype), input_tensor('b', (13, 19), dtype)
                        arrays = {'a': (np.arange(221).reshape(17, 13) % 7).astype(np.int8 if dtype == 'i8' else np.float32),
                                  'b': (np.arange(247).reshape(13, 19) % 5).astype(np.int8 if dtype == 'i8' else np.float32)}
                        expected = arrays['a'].astype(np.float64) @ arrays['b'].astype(np.float64)
                        schedule = Schedule(threads=2, task_policy='caller', matrix_engine=engine,
                            tile=(4, pool.target.sve_bits // 8, 1) if engine == 'sve' else (16, 32, 32))
                        exe = compiler.build(Kernel('caller_state', a @ b), backend=backend, schedule=schedule, pool=pool)
                        bundle_path = temp + '/' + backend + engine + dtype
                        export_bundle(exe, bundle_path)
                        loaded = load_bundle(bundle_path, pool=pool)
                        calls = [prepare(**arrays) for item in (exe, loaded)
                                 for prepare in (item.prepare, item.prepare_launch)]
                        changed = []
                        try:
                            for value, set_op in zip(original, (50, 63)):
                                length = 16 if value & 65535 != 16 else 32
                                new_value = libc.prctl(set_op, length | (1 << 17), 0, 0, 0)
                                self.assertEqual(new_value & 65535, length)
                                changed.append(new_value)
                            for call in calls:
                                np.testing.assert_array_equal(call()[0], expected)
                                self.assertEqual([libc.prctl(get, 0, 0, 0, 0) for get in (51, 64)], changed)
                                self.assertEqual(os.sched_getaffinity(0), affinity)
                        finally:
                            for value, set_op in zip(original, (50, 63)):
                                self.assertEqual(libc.prctl(set_op, value, 0, 0, 0), value)


if __name__ == '__main__': unittest.main()
