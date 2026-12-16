import ctypes
import os
import unittest

import numpy as np

from aks.testing import BufferCorruptionError, guarded_copy, guarded_empty


class GuardedArrayTests(unittest.TestCase):
    def test_layout_values_alignment_and_holes(self):
        base = np.arange(120, dtype='f4').reshape(10, 12)
        for source in (base, base.T, base[::2, ::-3], base[:0], base[0, 0:1].reshape(()),
                       np.broadcast_to(base[0, :1], (3, 5))):
            buffer = guarded_copy(source)
            self.assertEqual(buffer.array.strides, source.strides)
            self.assertEqual(buffer.array.shape, source.shape)
            self.assertEqual(buffer.array.dtype, source.dtype)
            self.assertEqual(buffer.array.flags.writeable, source.flags.writeable)
            self.assertEqual(buffer.array.ctypes.data % 64, 0)
            np.testing.assert_array_equal(buffer.array, source)
            buffer.check(unchanged=True)
            expected = np.zeros(buffer._storage.size, bool)
            for index in np.ndindex(source.shape):
                offset = buffer._offset + sum(i*s for i, s in zip(index, source.strides))
                expected[offset:offset+source.itemsize] = True
            np.testing.assert_array_equal(buffer._touched, expected)
            if buffer.array.size and buffer.array.flags.writeable:
                buffer.array[...] += 1
                buffer.check()
                with self.assertRaises(BufferCorruptionError) as error: buffer.check(unchanged=True)
                self.assertEqual(error.exception.region, 'array-values')

    def test_overlapping_views_and_storage_dtypes(self):
        source = np.lib.stride_tricks.as_strided(np.arange(4, dtype='i4'), (3, 2), (4, 4))
        copied = guarded_copy(source)
        np.testing.assert_array_equal(copied.array, source)
        self.assertEqual(np.count_nonzero(copied._touched), 16)
        for dtype in ('?', 'i1', 'u1', 'i4', 'f2', 'f4', 'f8', 'c8'):
            buffer = guarded_empty((2, 3), dtype)
            buffer.array[...] = 1
            buffer.check()
        try:
            import ml_dtypes
        except ImportError:
            return
        source = np.array([1, 2, 3], dtype=ml_dtypes.bfloat16)[::-1]
        copied = guarded_copy(source)
        np.testing.assert_array_equal(copied.array, source)
        copied.check(unchanged=True)

    def test_prefix_suffix_holes_and_bounded_error(self):
        for offset in (-1, 1, 9, 17):
            buffer = guarded_empty((3,), 'u1', strides=(8,))
            # First and last cases hit external guards; middle cases hit holes.
            ctypes.c_uint8.from_address(buffer.array.ctypes.data + offset).value ^= 255
            with self.assertRaises(BufferCorruptionError) as error: buffer.check()
            self.assertEqual(error.exception.region, 'outside-view')
            self.assertEqual(error.exception.offsets, (offset,))
        buffer = guarded_empty((0,), guard_bytes=300000)
        buffer._storage[:] = 0
        with self.assertRaises(BufferCorruptionError) as error: buffer.check()
        self.assertEqual(error.exception.byte_count, buffer._storage.size)
        self.assertEqual(len(error.exception.offsets), 8)

    def test_bitwise_input_snapshot_metadata_and_ownership(self):
        source = np.array([0x7fc00001, 0x80000000], dtype='u4').view('f4')
        buffer = guarded_copy(source)
        source[...] = 3
        buffer.check(unchanged=True)
        buffer.array.view('u4')[0] ^= 1
        with self.assertRaises(BufferCorruptionError): buffer.check(unchanged=True)
        buffer.check()
        buffer.array.shape = (1, 2)
        with self.assertRaisesRegex(RuntimeError, 'metadata'): buffer.check()
        buffer.array.shape = (2,)
        buffer.check()
        view = guarded_empty((5,), 'i4').array
        view[...] = 123
        np.testing.assert_array_equal(view, 123)

    def test_invalid_geometry_and_budget_before_allocation(self):
        for kwargs in ({'shape': (-1,)}, {'shape': (True,)}, {'shape': (1.5,)},
                       {'shape': (3,), 'strides': (2,)}, {'shape': (3,), 'strides': ()},
                       {'shape': (2,), 'strides': (1 << 50,)}, {'shape': (1,), 'alignment': 3},
                       {'shape': (1,), 'guard_bytes': 0}, {'shape': (1,), 'max_bytes': 2},
                       {'shape': (1,), 'dtype': 'O'}, {'shape': (1,), 'dtype': 'V0'},
                       {'shape': (1,), 'dtype': [('x', 'i4')]}, {'shape': (1,), 'dtype': ('i4', (2,))}):
            with self.assertRaises((ValueError, TypeError)): guarded_empty(**kwargs)
        with self.assertRaises(TypeError): guarded_copy([1, 2])
        with self.assertRaises(TypeError): guarded_copy(np.zeros(2), strides=(8,))
        with self.assertRaises(TypeError): guarded_empty(2).check(unchanged=1)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm guarded-array integration required')
class NativeGuardedArrayTests(unittest.TestCase):
    def test_source_example(self):
        from examples.source_memory_checks import run
        for backend in ('llvm', 'c'):
            run(backend)

    def test_sme_and_sve_outputs_workspace_and_deliberate_corruption(self):
        from aks import Kernel, Schedule, input_tensor
        from aks.runtime import Compiler
        compiler = Compiler()
        x, y = input_tensor('x', (17, 33)), input_tensor('y', (33, 19))
        lhs = guarded_copy(((np.arange(17*66, dtype='f4') % 19) / 19).reshape(17, 66)[:, ::-2])
        rhs = guarded_copy(((np.arange(33*38, dtype='f4') % 17) / 17).reshape(33, 38)[:, ::2])
        for backend in ('llvm', 'c'):
            for engine in ('sme', 'sve'):
                if engine == 'sme':
                    graph, inputs = Kernel('guarded_matrix', x @ y), dict(x=lhs.array, y=rhs.array)
                    expected = lhs.array.astype('f8') @ rhs.array.astype('f8')
                    shape, strides = (17, 19), (19*8, -8)
                else:
                    graph, inputs = Kernel('guarded_reduction', (x + 1).sum(1)), dict(x=lhs.array)
                    expected = (lhs.array.astype('f8') + 1).sum(1)
                    shape, strides = (17,), (-8,)
                schedule = Schedule(matrix_engine=engine, output_layout='strided',
                                    tile=(16, 32, 32) if engine == 'sme' else (1, 16, 1))
                executable = compiler.build(graph, backend=backend, schedule=schedule)
                output = guarded_empty(shape, 'f4', strides=strides)
                workspace = guarded_empty(executable.workspace_bytes, 'u1')
                call = executable.prepare(**inputs, outputs=(output.array,), workspace=workspace.array)
                for _ in range(2):
                    actual = call()[0]
                    np.testing.assert_allclose(actual, expected, rtol=4e-5, atol=4e-5)
                    output.check()
                    workspace.check()
                    lhs.check(unchanged=True)
                    rhs.check(unchanged=True)
                print('GUARDED_NATIVE_PASS', backend, engine, executable.workspace_bytes, flush=True)
        # A write inside allocated diagnostic storage, outside the logical view.
        ctypes.c_uint8.from_address(workspace.array.ctypes.data - 1).value ^= 255
        with self.assertRaises(BufferCorruptionError): workspace.check()


if __name__ == '__main__': unittest.main()
