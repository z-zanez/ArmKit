"""Validated buffer snapshots remain live guards when parent storage is retained."""
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks.runtime import PreparedCall
import test_stages


class SnapshotReuseTests(unittest.TestCase):
    def setUp(self):
        fixture = test_stages.StageTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.pool = fixture, fixture.pool
        self.x = np.arange(8, dtype='f4')
        self.y, self.z = np.empty_like(self.x), np.empty_like(self.x)
        self.first = fixture.call(self.x, self.y, lambda a, b: np.add(a, 1, out=b))
        self.second = fixture.call(self.y, self.z, lambda a, b: np.multiply(a, 3, out=b))
        self.batch = self.pool.prepare_sequence((self.first, self.second))

    def test_retention_validates_once_and_snapshots_only_new_arrays(self):
        previous = dict(zip(map(id, self.batch._buffers), self.batch._signatures))
        parent = np.empty(64, 'u1')
        with patch.object(PreparedCall, '_signature', wraps=PreparedCall._signature) as signature:
            self.batch._retain_buffer_metadata((self.x, parent, parent))
        self.assertEqual(signature.call_count, len(previous) + 1)
        self.assertEqual(sum(a is parent for a in self.batch._buffers), 1)
        for array, snapshot in zip(self.batch._buffers, self.batch._signatures):
            if id(array) in previous:
                self.assertIs(snapshot, previous[id(array)])
        for _ in range(2):
            self.x += 1
            self.batch()
            np.testing.assert_array_equal(self.z, (self.x + 1) * 3)
        parent.shape = (8, 8)
        with self.assertRaisesRegex(ValueError, 'metadata'):
            self.batch()
        parent.shape = (64,)
        self.batch()

    def test_old_metadata_change_is_rejected_before_retention(self):
        parent = np.empty(64, 'u1')
        buffers, signatures = self.batch._buffers, self.batch._signatures
        self.x.flags.writeable = False
        with self.assertRaisesRegex(ValueError, 'metadata'):
            self.batch._retain_buffer_metadata((parent,))
        self.assertIs(self.batch._buffers, buffers)
        self.assertIs(self.batch._signatures, signatures)
        self.x.flags.writeable = True
        self.batch._retain_buffer_metadata((parent,))
        self.batch()

    def test_distinct_views_have_distinct_guards_and_claims_are_preserved(self):
        parent = self.x.view()
        with self.first._claim(), self.assertRaisesRegex(RuntimeError, 'already in use'):
            self.batch._retain_buffer_metadata((parent,))
        self.batch._retain_buffer_metadata((parent,))
        self.assertTrue(any(a is parent for a in self.batch._buffers))
        parent.dtype = 'i4'
        with self.assertRaisesRegex(ValueError, 'metadata'):
            self.batch()
        parent.dtype = 'f4'
        self.batch()
        self.pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            self.batch._retain_buffer_metadata((parent,))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeSnapshotReuseTests(unittest.TestCase):
    def test_native_retention_checks_old_and_new_buffers(self):
        from aks import Kernel, input_tensor
        from aks.pool import NativePool
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as directory:
            compiler = Compiler(cache_dir=directory)
            with NativePool(2, compiler=compiler) as pool:
                symbol = input_tensor('x', (17,))
                executable = compiler.build(Kernel('snapshot_add', symbol + 1), backend='c')
                for mode in ('python', 'native'):
                    with self.subTest(mode=mode):
                        value = np.arange(17, dtype='f4')
                        call = executable.prepare(x=value)
                        batch = pool.prepare((call,), buffer_checks=mode)
                        parent = np.empty(64, 'u1')
                        batch._retain_buffer_metadata((parent, value, parent))
                        self.assertEqual(batch.buffer_checks, mode)
                        for _ in range(2):
                            value += 1
                            np.testing.assert_array_equal(batch()[0][0], value + 1)
                        guard = batch._metadata_guard
                        for array in (value, parent):
                            array.flags.writeable = False
                            with self.assertRaisesRegex(ValueError, 'metadata'):
                                batch._retain_buffer_metadata((np.empty(16, 'u1'),))
                            self.assertIs(batch._metadata_guard, guard)
                            with self.assertRaisesRegex(ValueError, 'metadata'):
                                batch()
                            array.flags.writeable = True
                            batch()
                        batch._retain_buffer_metadata(())
                        parent.shape = (8, 8)
                        with self.assertRaisesRegex(ValueError, 'metadata'):
                            batch()
                        parent.shape = (64,)
                        batch()


if __name__ == '__main__':
    unittest.main()
