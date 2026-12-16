import ctypes
import os
import platform
from pathlib import Path
import unittest

import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.runtime import Compiler
from aks.sve_prefix import capacity


class PrefixSourceTests(unittest.TestCase):
    def test_predication_and_rejections(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        x = input_tensor('x', (65,))
        for graph, expected in ((Kernel('pointwise', x ** 1.5), 65),
                                (Kernel('reduction', x.sum()), None),
                                (Kernel('shift', x[1:]), None)):
            program = lower_sve(graph, schedule, target)
            self.assertEqual(capacity(program), expected,
                (program.schedule, program.workspace_bytes, program.sve_bits,
                 [(node.op, node.shape) for node in graph.nodes]))
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                source = emitter().emit(program)
                self.assertEqual('aks_kernel_prefix(' in source, expected is not None)


@unittest.skipUnless(platform.machine() == 'aarch64' and os.environ.get('AKS_TEST_ARTIFACTS'),
                     'requires scheduled Arm execution')
class NativePrefixTests(unittest.TestCase):
    def test_constant_powers_and_pressure_reordering(self):
        from unittest.mock import patch
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'power-pressure')
        target = Target.host()
        size = 4 * (target.sve_bits // 32)
        schedule = Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1))
        x = input_tensor('x', (size,))
        graph = Kernel('fixed_powers', (x ** 0., x ** 1., x ** 2.))
        values = np.resize(np.array([0., -0., .1, -2., 1e-30, 1e30, np.inf, -np.inf, np.nan], 'f4'), size)
        for backend in ('c', 'llvm'):
            compiled = compiler.build(graph, backend=backend, schedule=schedule, target=target)
            actual = compiled(x=values)
            with np.errstate(all='ignore'):
                expected = [np.ones_like(values), values, values * values]
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
                known = ~np.isnan(b)
                np.testing.assert_array_equal(a[known].view('u4'), b[known].view('u4'))

        parts = [input_tensor('p' + str(i), (2, size + 1)) ** 1.25 for i in range(9)]
        first, second = parts[0], parts[0] * 2
        for part in parts[1:]:
            first, second = first + part, second + part * 2
        graph = Kernel('pressure', (first, second))
        data = {node.attr('name'): np.linspace(.125, 2, 2 * (size + 1), dtype='f4').reshape(2, size + 1)
                for node in graph.inputs}
        for backend in ('c', 'llvm'):
            candidate = compiler.build(graph, backend=backend, schedule=schedule, target=target)
            with patch('aks.register_pressure.acyclic_simd_liveness', return_value=None):
                previous = compiler.build(graph, backend=backend, schedule=schedule, target=target)
            self.assertNotEqual(candidate.library, previous.library)
            for a, b in zip(candidate(**data), previous(**data)):
                np.testing.assert_array_equal(a.view('u4'), b.view('u4'))

    def test_tails_strides_guards_and_mixed_power(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'prefix')
        target = Target.host()
        n = 4 * (target.sve_bits // 32) + 3
        x = input_tensor('x', (n,))
        table = input_tensor('table', (3,))
        common = x ** 1.5
        graph = Kernel('prefix', (common + table[1],
            (x.cast('f64') / 3.7).cast('f32') + common))
        for backend in ('c', 'llvm'):
            plan = compiler.plan(graph, backend=backend, target=target)
            artifact = compiler.compile(graph, backend=backend,
                schedule=Schedule(**plan['schedule']), target=target)
            handle = ctypes.CDLL(str(artifact.library))
            handle.aks_workspace_size.restype = ctypes.c_uint64
            workspace = ctypes.create_string_buffer(max(1, handle.aks_workspace_size()))
            call = handle.aks_kernel_prefix
            pointer = ctypes.POINTER(ctypes.c_void_p)
            call.argtypes = [pointer, pointer, ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p, ctypes.c_int64]
            call.restype = ctypes.c_int
            class Row(ctypes.Structure):
                _fields_ = [('inputs', pointer), ('outputs', pointer),
                            ('strides', ctypes.POINTER(ctypes.c_int64)),
                            ('workspace', ctypes.c_void_p), ('count', ctypes.c_int64)]
            batch = handle.aks_kernel_prefix_batch
            batch.argtypes = [ctypes.POINTER(Row), ctypes.c_int64]
            batch.restype = ctypes.c_int
            size = handle.aks_prefix_capacity
            size.restype = ctypes.c_int64
            self.assertEqual(size(), n)
            values = np.linspace(.25, 4, n * 2, dtype='f4')[::2]
            tables = np.array([1, 2, 3], dtype='f4')
            for data in (values, values[::-1]):
                bindings = {'x': data, 'table': tables}
                addresses = (ctypes.c_void_p * len(graph.inputs))(
                    *(bindings[node.attr('name')].ctypes.data for node in graph.inputs))
                strides = (ctypes.c_int64 * len(graph.inputs))(
                    *(bindings[node.attr('name')].strides[0] // 4 for node in graph.inputs))
                full = [np.empty(n, 'f4') for _ in graph.outputs]
                full_addresses = (ctypes.c_void_p * len(full))(*(a.ctypes.data for a in full))
                handle.aks_kernel.argtypes = call.argtypes[:-1]
                self.assertEqual(handle.aks_kernel(addresses, full_addresses, strides, workspace), 0)
                for count in (0, 1, 3, 15, 16, 17, n - 1, n):
                    output = [np.full(n + 2, -12345., 'f4') for _ in full]
                    out = (ctypes.c_void_p * len(output))(*(a[1:].ctypes.data for a in output))
                    self.assertEqual(call(addresses, out, strides, None, count), 0)
                    for actual, expected in zip(output, full):
                        np.testing.assert_array_equal(actual[1:count+1].view('u4'), expected[:count].view('u4'))
                        self.assertTrue(np.all(actual[count+1:] == -12345.))
                        self.assertEqual(actual[0], -12345.)
                self.assertEqual(call(None, None, None, None, -1), -1)
                self.assertEqual(call(None, None, None, None, n + 1), -1)
                self.assertEqual(call(None, None, None, None, 0), 0)
                self.assertEqual(batch(None, 0), 0)
                self.assertEqual(batch(None, -1), -1)
                rows = (Row * 3)(*(Row(addresses, full_addresses, strides, None, n) for _ in range(3)))
                self.assertEqual(batch(rows, 3), 0)
                for actual, expected in zip(full, output):
                    np.testing.assert_array_equal(actual.view('u4'), expected[1:n+1].view('u4'))

            # Place an actually short input immediately before an inaccessible
            # page; output sentinels alone cannot detect speculative tail reads.
            import mmap
            libc = ctypes.CDLL(None)
            libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            for count in (1, target.sve_bits // 32 + 1):
                mapping = mmap.mmap(-1, 2 * mmap.PAGESIZE)
                base = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
                address = base + mmap.PAGESIZE - 4 * count
                short = (ctypes.c_float * count).from_address(address)
                for i in range(count): short[i] = 1.25
                self.assertEqual(libc.mprotect(base + mmap.PAGESIZE, mmap.PAGESIZE, 0), 0)
                bindings = {'x': address, 'table': tables.ctypes.data}
                addresses = (ctypes.c_void_p * len(graph.inputs))(
                    *(bindings[node.attr('name')] for node in graph.inputs))
                strides = (ctypes.c_int64 * len(graph.inputs))(*(1 for _ in graph.inputs))
                self.assertEqual(call(addresses, full_addresses, strides, None, count), 0)
                self.assertEqual(libc.mprotect(base + mmap.PAGESIZE, mmap.PAGESIZE, 3), 0)
                mapping.close()


if __name__ == '__main__':
    unittest.main()
