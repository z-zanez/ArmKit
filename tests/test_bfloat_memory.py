import gc
import importlib.util
import unittest
import numpy as np

from aks import NumaBufferPool, bfloat16_dtype
from aks.async_runtime import AsyncRuntime
from aks.bfloat16 import is_numeric_storage
import test_memory as memory_tests
import test_async_runtime as async_tests


class StorageDtypeTests(unittest.TestCase):
    def test_reject_non_numeric_records(self):
        for dtype in ('V2', 'S2', 'U2', 'O', 'datetime64[ns]', [('x', 'f4')], ('f4', (2,))):
            self.assertFalse(is_numeric_storage(dtype))
        for dtype in ('?', 'i1', 'u8', 'f2', 'f4', 'f8', 'c8', 'c16'):
            self.assertTrue(is_numeric_storage(dtype))


@unittest.skipUnless(importlib.util.find_spec('ml_dtypes'), 'requires BF16 storage extra')
class BFloatMemoryTests(unittest.TestCase):
    def setUp(self):
        memory_tests.AllocatorTests.setUp(self)
        async_tests.AsyncRuntimeTests.setUp(self)

    def test_numa_pool_zeroing_reuse_and_lifetime(self):
        dtype = bfloat16_dtype()
        self.assertTrue(is_numeric_storage(dtype))
        direct = self.allocator.zeros(17, dtype)
        self.assertEqual(direct.dtype, dtype)
        np.testing.assert_array_equal(direct.view('u2'), 0)
        del direct
        gc.collect()
        with NumaBufferPool(self.allocator) as pool:
            value = pool.zeros(17, dtype)
            value.view('u2')[:] = 0xFFFF
            del value
            gc.collect()
            self.assertEqual(pool.stats['live_bytes'], 0)
            value = pool.zeros(17, dtype)
            np.testing.assert_array_equal(value.view('u2'), 0)
            self.assertEqual(pool.stats['hits'], 1)
            view = value[::2]
            del value
            gc.collect()
            self.assertGreater(pool.stats['live_bytes'], 0)
            del view
            gc.collect()
            self.assertEqual(pool.stats['live_bytes'], 0)
        self.assertEqual(self.allocator.used_bytes, 0)

    def test_async_copy_preserves_all_bfloat_bit_patterns(self):
        source = np.arange(65536, dtype='u2').view(bfloat16_dtype())
        output = np.empty_like(source)
        runtime = async_tests.AsyncRuntimeTests.runtime(self)
        runtime.copy(source, output).wait(5)
        np.testing.assert_array_equal(output.view('u2'), source.view('u2'))
        with self.assertRaises(TypeError): runtime.copy(source.view('V2'), output.view('V2'))
        with self.assertRaises(ValueError): runtime.copy(source, output.view('u2'))
        output.flags.writeable = False
        with self.assertRaises(ValueError): runtime.copy(source, output)


if __name__ == '__main__': unittest.main()
