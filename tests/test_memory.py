from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import mmap
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np

from aks.memory import MemoryNode, MemoryTopology, NumaAllocator, _LinuxPlacement


class MemoryTopologyTests(unittest.TestCase):
    def fixture(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / 'online').write_text('0,2,7,9')
        (root / 'status').write_text('Name: test\nMems_allowed_list:\t2,7,9\n')
        for node, size in ((0, 100), (2, 64), (7, 16), (9, 0)):
            base = root / f'node{node}'
            base.mkdir()
            (base / 'meminfo').write_text(f'Node {node} MemTotal: {size} kB\nNode {node} MemFree: 8 kB\n')
            (base / 'cpulist').write_text('' if node == 7 else '0-3')
            (base / 'distance').write_text('10 20 30 40')
        return root

    def test_allowed_memory_only_and_zero_capacity(self):
        root = self.fixture()
        result = MemoryTopology.discover(sysfs=root, status=root / 'status')
        self.assertEqual([node.node for node in result.nodes], [2, 7])
        self.assertEqual(result.get(7).cpus, ())
        self.assertEqual(result.get(2).total_bytes, 65536)
        self.assertEqual(result.to_dict()['memory_kind'], 'unclassified')
        for node in (0, 9, -1, True):
            with self.assertRaises(ValueError): result.get(node)

    def test_malformed_and_missing_metadata(self):
        root = self.fixture()
        (root / 'status').write_text('Name: test\n')
        with self.assertRaisesRegex(ValueError, 'Mems_allowed'):
            MemoryTopology.discover(sysfs=root, status=root / 'status')
        (root / 'status').write_text('Mems_allowed_list: 7\n')
        (root / 'node7/distance').write_text('-1')
        with self.assertRaisesRegex(ValueError, 'distances'):
            MemoryTopology.discover(sysfs=root, status=root / 'status')
        (root / 'node7/distance').unlink()
        with self.assertRaisesRegex(RuntimeError, 'discover'):
            MemoryTopology.discover(sysfs=root, status=root / 'status')


class AllocatorTests(unittest.TestCase):
    def setUp(self):
        self.topology = MemoryTopology((MemoryNode(7, 65536, 65536, (), (10,)),))
        real_mmap = mmap.mmap
        patches = [patch.object(MemoryTopology, 'host', return_value=self.topology),
                   patch('aks.memory.os.sysconf', return_value=4096, create=True),
                   patch('aks.memory._LinuxPlacement'),
                   patch('aks.memory.mmap.mmap', side_effect=lambda fd, length, **kw: real_mmap(fd, length))]
        for name in ('MAP_PRIVATE', 'MAP_ANONYMOUS', 'PROT_READ', 'PROT_WRITE'):
            patches.append(patch.object(mmap, name, 1, create=True))
        mocks = []
        for item in patches:
            mocks.append(item.start())
            self.addCleanup(item.stop)
        self.host = mocks[0]
        self.placement = mocks[2].return_value
        self.placement.residency.side_effect = lambda address, size, page: {7: size // page}
        self.allocator = NumaAllocator(7, budget_bytes=8192)

    def test_array_views_keep_page_budget(self):
        array = self.allocator.zeros((17, 19))
        self.assertIs(type(array), np.ndarray)
        self.assertEqual(self.allocator.used_bytes, 4096)
        np.testing.assert_array_equal(array, 0)
        array[:] = 3
        view = array[::-1, ::2]
        del array
        gc.collect()
        self.assertEqual(self.allocator.used_bytes, 4096)
        np.testing.assert_array_equal(view, 3)
        del view
        gc.collect()
        self.assertEqual(self.allocator.used_bytes, 0)

    def test_budget_failure_and_reuse(self):
        a = self.allocator.zeros(1025)
        self.assertEqual(self.allocator.used_bytes, 8192)
        with self.assertRaises(MemoryError): self.allocator.zeros(1)
        del a
        gc.collect()
        b = self.allocator.zeros(1)
        self.assertEqual(self.allocator.used_bytes, 4096)
        self.assertEqual(b[0], 0)

    def test_failed_bind_or_verification_releases_budget(self):
        self.placement.bind.side_effect = OSError('denied')
        with self.assertRaises(OSError): self.allocator.zeros(1)
        self.assertEqual(self.allocator.used_bytes, 0)
        self.placement.bind.side_effect = None
        self.placement.residency.return_value = {2: 1}
        self.placement.residency.side_effect = None
        with self.assertRaisesRegex(RuntimeError, 'residency mismatch'): self.allocator.zeros(1)
        self.assertEqual(self.allocator.used_bytes, 0)
        self.placement.residency.side_effect = OSError('query denied')
        with self.assertRaises(OSError): self.allocator.zeros(1)
        self.assertEqual(self.allocator.used_bytes, 0)

    def test_validation_zero_and_scalar(self):
        for shape in ((-1,), (True,), (1.5,)):
            with self.assertRaises(ValueError): self.allocator.zeros(shape)
        for dtype in (object, 'S4', [('x', 'f4')], ('f4', (2,))):
            with self.assertRaises(TypeError): self.allocator.zeros(1, dtype)
        with self.assertRaises(OverflowError): self.allocator.zeros((2 ** 63,))
        self.assertEqual(self.allocator.zeros((0, 3)).shape, (0, 3))
        self.assertEqual(self.allocator.used_bytes, 0)
        self.assertEqual(self.allocator.zeros((), np.int8).shape, ())

    def test_recheck_allowed_nodes_and_fork(self):
        self.host.return_value = MemoryTopology(())
        with self.assertRaises(ValueError): self.allocator.zeros(1)
        self.assertEqual(self.allocator.used_bytes, 0)
        with patch('aks.memory.os.getpid', return_value=-1):
            with self.assertRaisesRegex(RuntimeError, 'after fork'): self.allocator.zeros(1)
            with self.assertRaises(RuntimeError): _ = self.allocator.used_bytes

    def test_buffer_export_prevents_early_close(self):
        array = self.allocator.zeros(8)
        base = array
        while isinstance(base, np.ndarray): base = base.base
        mapping = base.obj
        with self.assertRaises(BufferError): mapping.close()
        self.assertEqual(self.allocator.used_bytes, 4096)
        array[:] = 1
        np.testing.assert_array_equal(array, 1)

    def test_array_owns_allocator(self):
        ref = weakref.ref(self.allocator)
        array = self.allocator.zeros(3)
        del self.allocator
        gc.collect()
        self.assertIsNotNone(ref())
        del array
        gc.collect()
        self.assertIsNone(ref())

    def test_concurrent_budget_reservations(self):
        def allocate(index):
            try:
                return self.allocator.zeros(1)
            except MemoryError:
                return None
        with ThreadPoolExecutor(max_workers=8) as pool:
            arrays = list(pool.map(allocate, range(16)))
        self.assertEqual(sum(array is not None for array in arrays), 2)
        self.assertEqual(self.allocator.used_bytes, 8192)
        del arrays
        gc.collect()
        self.assertEqual(self.allocator.used_bytes, 0)


class PlacementMaskTests(unittest.TestCase):
    def test_mask_word_boundaries_have_zero_sentinel(self):
        placement = _LinuxPlacement.__new__(_LinuxPlacement)
        placement.library = Mock()
        placement.library.mbind.return_value = 0
        bits = ctypes.sizeof(ctypes.c_ulong) * 8
        for node in (0, 1, bits - 1, bits, 2 * bits - 1, 1023):
            placement.bind(4096, 8192, node)
            address, size, mode, mask, maxnode, flags = placement.library.mbind.call_args.args
            self.assertEqual((address, size, mode, flags), (4096, 8192, 2, 0))
            self.assertGreater(maxnode - 1, node)
            self.assertEqual(maxnode, len(mask) * bits)
            self.assertEqual(sum(int(word) << (i * bits) for i, word in enumerate(mask)), 1 << node)


@unittest.skipUnless(os.environ.get('AKS_MEMORY_TESTS') == '1', 'requires scheduled Linux NUMA environment')
class NativeMemoryTests(unittest.TestCase):
    def test_each_allowed_node(self):
        page = os.sysconf('SC_PAGE_SIZE')
        for node in MemoryTopology.host().nodes:
            if node.free_bytes < page * 16: continue
            with self.subTest(node=node.node):
                allocator = NumaAllocator(node.node, budget_bytes=page * 4)
                a = allocator.zeros(page // 4 + 1)
                self.assertEqual(allocator.used_bytes, page * 2)
                a[:] = 7
                np.testing.assert_array_equal(a, 7)
                view = a[::2]
                del a
                gc.collect()
                self.assertEqual(allocator.used_bytes, page * 2)
                del view
                gc.collect()
                self.assertEqual(allocator.used_bytes, 0)


@unittest.skipUnless(os.environ.get('AKS_MEMORY_TESTS') == '1' and
                     os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires NUMA and native compiler')
class NativeMemoryKernelTests(unittest.TestCase):
    def test_generated_gemm_and_prepared_lifetimes(self):
        from aks import Kernel, Schedule, Target, input_tensor
        from aks.runtime import Compiler
        nodes = MemoryTopology.host().nodes
        page = os.sysconf('SC_PAGE_SIZE')
        inputs = NumaAllocator(nodes[0].node, budget_bytes=page * 64)
        outputs = NumaAllocator(nodes[-1].node, budget_bytes=page * 64)
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=temporary)
            target = Target.host()
            x, y = input_tensor('x', (17, 13)), input_tensor('y', (13, 19))
            kernel = Kernel('numa_memory_gemm', x @ y)
            schedule = Schedule(matrix_engine='sme', tile=(target.sme_bits // 32, target.sme_bits // 16, 32))
            for backend in ('llvm', 'c'):
                for mode in ('python', 'native'):
                    executable = compiler.build(kernel, schedule=schedule, backend=backend, call_mode=mode)
                    a, b = inputs.zeros((17, 13)), inputs.zeros((13, 19))
                    a[:] = np.arange(221).reshape(17, 13) / 100
                    b[:] = np.arange(247).reshape(13, 19) / 100
                    expected = a.astype(np.float64) @ b.astype(np.float64)
                    output = outputs.zeros((17, 19))
                    scratch = outputs.zeros(executable.workspace_bytes, np.uint8)
                    executable(x=a, y=b, outputs=(output,), workspace=scratch)
                    np.testing.assert_allclose(output, expected, rtol=2e-5, atol=1e-6)
                    prepared = executable.prepare(x=a, y=b, outputs=(output,), workspace=scratch)
                    del a, b, output, scratch
                    gc.collect()
                    self.assertGreater(inputs.used_bytes, 0)
                    self.assertGreater(outputs.used_bytes, 0)
                    np.testing.assert_allclose(prepared()[0], expected, rtol=2e-5, atol=1e-6)
                    del prepared
                    gc.collect()
                    self.assertEqual(inputs.used_bytes, 0)
                    self.assertEqual(outputs.used_bytes, 0)


if __name__ == '__main__': unittest.main()
