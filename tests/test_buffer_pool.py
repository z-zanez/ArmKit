import gc
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks.memory import MemoryTopology, NumaAllocator, NumaBufferPool
import test_memory


class BufferPoolTests(unittest.TestCase):
    setUp = test_memory.AllocatorTests.setUp

    def pool(self, **kwargs):
        pool = NumaBufferPool(self.allocator, **kwargs)
        self.addCleanup(pool.close)
        return pool

    def test_reuses_same_mapping_and_zeroes_contents(self):
        pool = self.pool()
        a = pool.zeros((7, 11))
        self.assertIs(type(a), np.ndarray)
        a[:] = 42
        address = a.ctypes.data
        del a
        gc.collect()
        self.assertEqual(pool.stats['cached_bytes'], 4096)
        self.assertEqual(pool.stats['live_bytes'], 0)
        b = pool.zeros(16, np.float64)
        self.assertEqual(b.ctypes.data, address)
        np.testing.assert_array_equal(b, 0)
        self.assertEqual(pool.stats['hits'], 1)
        self.assertEqual(pool.stats['misses'], 1)

    def test_nested_views_and_exports_delay_reuse(self):
        pool = self.pool()
        a = pool.zeros(128)
        address = a.ctypes.data
        view = a[::2][::-1]
        export = memoryview(view)
        del a, view
        gc.collect()
        b = pool.zeros(128)
        self.assertNotEqual(b.ctypes.data, address)
        self.assertEqual(pool.stats['live_bytes'], 8192)
        with self.assertRaises(MemoryError): pool.zeros(1)
        del export
        gc.collect()
        c = pool.zeros(128)
        self.assertEqual(c.ctypes.data, address)
        del b, c
        gc.collect()
        self.assertEqual(pool.trim(), 8192)
        self.assertEqual(self.allocator.used_bytes, 0)

    def test_close_retains_live_views_but_drops_cache(self):
        pool = self.pool()
        a, b = pool.zeros(1), pool.zeros(1)
        view = a[:]
        del a, b
        gc.collect()
        pool.close()
        self.assertEqual(self.allocator.used_bytes, 4096)
        view[:] = 7
        np.testing.assert_array_equal(view, 7)
        with self.assertRaises(RuntimeError): pool.zeros(1)
        with self.assertRaises(RuntimeError): pool.__enter__()
        del view
        gc.collect()
        self.assertEqual(self.allocator.used_bytes, 0)
        pool.close()

    def test_cache_limit_and_shape_bins(self):
        pool = self.pool(max_cached_bytes=4096)
        a = pool.zeros(1025)
        del a
        gc.collect()
        self.assertEqual(pool.stats['cached_bytes'], 0)
        self.assertEqual(self.allocator.used_bytes, 0)
        a = pool.zeros(1)
        del a
        gc.collect()
        b = pool.zeros(1025)
        self.assertEqual(pool.stats['cached_bytes'], 0)
        self.assertEqual(pool.stats['live_bytes'], 8192)
        self.assertEqual(self.allocator.used_bytes, 8192)

    def test_limits_empty_validation_and_fork(self):
        for limit in (-1, True, 8193):
            with self.assertRaises(ValueError): NumaBufferPool(self.allocator, max_cached_bytes=limit)
        with self.assertRaises(TypeError): NumaBufferPool(object())
        pool = self.pool()
        for shape in ((-1,), (False,), (1.5,)):
            with self.assertRaises(ValueError): pool.zeros(shape)
        with self.assertRaises(TypeError): pool.zeros(1, object)
        with self.assertRaises(OverflowError): pool.zeros(2 ** 63)
        self.assertEqual(pool.zeros((0, 1)).size, 0)
        self.assertEqual(self.allocator.used_bytes, 0)
        with patch('aks.memory.os.getpid', return_value=-1):
            with self.assertRaises(RuntimeError): pool.zeros(1)
            with self.assertRaises(RuntimeError): pool.trim()
            with self.assertRaises(RuntimeError): pool.close()
            with self.assertRaises(RuntimeError): _ = pool.stats

    def test_reuse_rechecks_current_allowed_nodes(self):
        pool = self.pool()
        a = pool.zeros(1)
        del a
        gc.collect()
        self.host.return_value = MemoryTopology(())
        with self.assertRaises(ValueError): pool.zeros(1)
        self.assertEqual(pool.stats['hits'], 0)


@unittest.skipUnless(os.environ.get('AKS_MEMORY_TESTS') == '1', 'requires scheduled NUMA environment')
class NativeBufferPoolTests(unittest.TestCase):
    def test_native_reuse_and_page_residency(self):
        page = os.sysconf('SC_PAGE_SIZE')
        for node in MemoryTopology.host().nodes:
            allocator = NumaAllocator(node.node, budget_bytes=page * 8)
            with NumaBufferPool(allocator) as pool:
                for i in range(8):
                    a = pool.zeros(17)
                    address = a.ctypes.data
                    a[:] = i
                    np.testing.assert_array_equal(a, i)
                    self.assertEqual(allocator._placement.residency(address, page, page), {node.node: 1})
                    del a
                    gc.collect()
                self.assertEqual(pool.stats['hits'], 7)
            self.assertEqual(allocator.used_bytes, 0)


if __name__ == '__main__': unittest.main()
