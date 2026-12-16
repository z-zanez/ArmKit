"""Constant integer division on scalar and predicated vector paths."""
import os
import unittest

import numpy as np

from aks import Kernel, Schedule, arange, input_tensor, jit
from test_auto_schedule import TARGET, offline_compiler


@jit(backend='llvm')
def quotients(x):
    return x // 1, x % 1, x // 2, x % 2, x // 32, x % 32, x // 1073741824, x % 1073741824


@jit(backend='c')
def byte_ops(x):
    return x // 8, x % 8


class ConstantDivisorTests(unittest.TestCase):
    def test_reciprocal_emission(self):
        x = input_tensor('x', (1031,), 'i32')
        graph = Kernel('bounded_div', x + arange(1031) // 7)
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
        for backend, opcode in (('llvm', 'llvm.aarch64.sve.umulh.'), ('c', 'svmulh_u32_x')):
            source, _, _ = offline_compiler()._source(graph, backend, schedule, TARGET)
            self.assertIn(opcode, source)

    def test_reciprocal_bounds(self):
        from aks.integer import _unsigned_reciprocal
        self.assertIsNone(_unsigned_reciprocal(arange(-1, 9), 3))
        self.assertIsNone(_unsigned_reciprocal(input_tensor('v', (9,), 'i32'), 3))
        for d in (3, 5, 7, 11, 19, 127, 513, 1535, 65535, 2**30+1, 2**31-1):
            m, s = _unsigned_reciprocal(arange(0, 2147483647), d)
            for x in (0, 1, d-1, d, (2147483646//d)*d-1, 2147483646):
                self.assertEqual((x*m) >> (32+s), x//d)

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'requires native compiler')
    def test_reciprocal_native(self):
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def split(x):
                i = arange(1031)
                return x + i // 7, x + i % 7, x + i // 33, x + i % 33
            with split:
                data = np.arange(1031, dtype=np.int32)
                actual = split(data)
                for a, b in zip(actual, (data//7, data%7, data//33, data%33)):
                    np.testing.assert_array_equal(a, data + b)

    def test_emission(self):
        compiler = offline_compiler()
        x = input_tensor('x', (3, 35), 'i32')
        for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
            for d in (1, 2, 32, 1 << 30, 0, -1, -2, 7):
                graph = Kernel('divs', (x // d, x % d))
                for backend in ('llvm', 'c'):
                    source, _, _ = compiler._source(graph, backend, schedule, TARGET)
                    if backend == 'llvm':
                        divides = [line for line in source.splitlines()
                                   if 'sdiv' in line and 'i32' in line and 'declare' not in line]
                        self.assertEqual(bool(divides), d in (0, -1, -2, 7),
                                         (schedule.matrix_engine, d, divides[:2]))
                    elif schedule.matrix_engine == 'sve' and d > 0 and d != 7:
                        self.assertNotIn('svdiv_s32', source)

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'requires native compiler')
    def test_native(self):
        self.addCleanup(quotients.close)
        self.addCleanup(byte_ops.close)
        for op, dtype, ds in ((quotients, 'i4', (1, 2, 32, 1 << 30)),
                              (byte_ops, 'i1', (8,)), (byte_ops, 'u1', (8,))):
            info = np.iinfo(dtype)
            values = np.arange(-128 if info.min < 0 else 0, 128 if info.min < 0 else 256, dtype=dtype)
            x = np.concatenate((values, np.array([info.min, info.max, 0], dtype=dtype)))
            for data in (x, x[::-1]):
                outputs = op(data)
                for i, d in enumerate(ds):
                    np.testing.assert_array_equal(outputs[2*i], data // d)
                    np.testing.assert_array_equal(outputs[2*i+1], data % d)
