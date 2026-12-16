from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.buffer_guard import prepare_native_entry
from aks.runtime import Compiler, Executable, JITKernel, NativeExecutable


class NativeEntryTests(unittest.TestCase):
    def test_invalid_modes_and_parallel_contract(self):
        kernel = Kernel('pointwise', input_tensor('x', (7,)) + 1)
        compiler = Compiler.__new__(Compiler)
        with patch('aks.runtime.platform.system', return_value='Linux'):
            for mode in ('unchecked', None, 1):
                with self.assertRaisesRegex(ValueError, 'call_mode'):
                    compiler.build(kernel, call_mode=mode)
                with self.assertRaisesRegex(ValueError, 'call_mode'):
                    JITKernel(kernel, compiler=Mock(), call_mode=mode)
            with self.assertRaisesRegex(ValueError, 'serial'):
                compiler.build(kernel, call_mode='native', schedule=Schedule(threads=2))

    def test_explicit_jit_mode_reaches_compiler_and_reuses_artifact(self):
        kernel = Kernel('symbolic', input_tensor('x', ('N',)) + 1)
        compiler = Mock()
        compiler.build.return_value = lambda **kwargs: kwargs
        jit = JITKernel(kernel, compiler=compiler, call_mode='native')
        values = np.ones(7, np.float32)
        jit(x=values)
        jit(x=values)
        self.assertEqual(compiler.build.call_count, 1)
        self.assertEqual(compiler.build.call_args.kwargs['call_mode'], 'native')

    def test_native_binding_requires_compiler_serial_and_concrete(self):
        with patch('aks.buffer_guard.platform.system', return_value='Linux'):
            with self.assertRaisesRegex(ValueError, 'compiler'): prepare_native_entry(None, object())
            with self.assertRaisesRegex(TypeError, 'serial'): prepare_native_entry(object(), object())
            executable = Executable.__new__(Executable)
            executable._resolver = None
            executable.kernel = Kernel('symbolic', input_tensor('x', ('N',)) + 1)
            with self.assertRaisesRegex(ValueError, 'concrete'): prepare_native_entry(object(), executable)

    def test_wrapper_properties_and_prepared_path(self):
        executable = Mock(kernel=object(), library=Path('kernel.so'), metadata={}, workspace_bytes=16)
        entry = Mock(return_value=('result',))
        with patch('aks.buffer_guard.prepare_native_entry', return_value=entry):
            native = NativeExecutable(executable, object())
        data, output, workspace = object(), object(), object()
        self.assertEqual(native(x=data, outputs=(output,), workspace=workspace), ('result',))
        entry.assert_called_once_with({'x': data}, (output,), workspace, executable)
        self.assertIs(native.kernel, executable.kernel)
        self.assertIs(native.metadata, executable.metadata)
        self.assertEqual(native.library, executable.library)
        self.assertEqual(native.workspace_bytes, 16)
        arrays = [np.ones(7, np.float32)]
        buffers = arrays, (np.empty(7, np.float32),), np.empty(0, np.uint8)
        executable._prepare_buffers.return_value = buffers
        with patch('aks.runtime._native_prepared_call') as prepared:
            self.assertIs(native.prepare(x=data), prepared.return_value)
            prepared.assert_called_once_with(executable, *buffers, native._compiler)
        executable._prepare_buffers.assert_called_once_with({'x': data}, None, None)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native compiler')
class NativeOrdinaryEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'native-ordinary-entry'
        cls.compiler = Compiler(cache_dir=root)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def build(self, kernel, backend='llvm', **kwargs):
        return self.compiler.build(kernel, backend=backend, call_mode='native', **kwargs)

    def pointwise(self, backend='llvm'):
        x = input_tensor('x', (17,))
        return self.build(Kernel('native_ordinary_pointwise', x * 2 + 1), backend)

    def test_types_strides_allocation_and_output_sequences(self):
        for backend in ('llvm', 'c'):
            for dtype, name in [('f32', 'float32'), ('f64', 'float64'), ('i32', 'int32'),
                                ('i8', 'int8'), ('u8', 'uint8'), ('bool', 'bool')]:
                x = input_tensor('x', (17,), dtype)
                native = self.build(Kernel('native_ordinary_types', ~x if dtype == 'bool' else x + x), backend)
                base = (np.arange(34) % 7).astype(name)
                for value in (base[:17], base[::2], base[1::2][::-1]):
                    value.flags.writeable = False
                    expected = ~value if dtype == 'bool' else value + value
                    np.testing.assert_array_equal(native(x=value)[0], expected)
                    output = np.empty_like(expected)
                    workspace = np.empty(native.workspace_bytes, np.uint8)
                    result = native(x=value, outputs=(a for a in [output]), workspace=workspace)
                    self.assertIs(result[0], output)
                    np.testing.assert_array_equal(output, expected)

    def test_empty_scalar_and_multiple_outputs(self):
        for backend in ('llvm', 'c'):
            for shape in ((), (0,), (2, 0), (3, 5)):
                x = input_tensor('x', shape)
                native = self.build(Kernel('native_ordinary_outputs', (x + 1, x - 1)), backend)
                values = np.ones(shape, np.float32)
                first, second = native(x=values)
                np.testing.assert_array_equal(first, values + 1)
                np.testing.assert_array_equal(second, values - 1)
                if values.size:
                    with self.assertRaises(ValueError): native(x=values, outputs=(first, first))
                    np.testing.assert_array_equal(first, values + 1)

    def test_symbolic_jit_and_prepared_fallback(self):
        for backend in ('llvm', 'c'):
            x = input_tensor('x', ('N',))
            jit = JITKernel(Kernel('native_ordinary_symbolic', x * 3 + 1),
                            compiler=self.compiler, backend=backend, call_mode='native')
            for size in (17, 5, 0, 17):
                values = np.arange(size, dtype=np.float32)[::-1]
                np.testing.assert_array_equal(jit(x=values)[0], values * 3 + 1)
            self.assertEqual(len(jit.specializations), 3)
            for executable in jit.specializations.values(): self.assertIsInstance(executable, NativeExecutable)
            native = self.pointwise(backend)
            values = np.ones(17, np.float32)
            prepared = native.prepare(x=values)
            np.testing.assert_array_equal(prepared()[0], values * 2 + 1)

    def test_input_contract_failures_do_not_write(self):
        native = self.pointwise()
        values = np.arange(17, dtype=np.float32)
        output = np.full(17, -123, np.float32)
        unaligned = np.ndarray((17,), dtype=np.float32, buffer=np.empty(69, np.uint8), offset=1)
        odd_stride = np.ndarray((17,), dtype=np.float32, buffer=np.empty(100, np.uint8), strides=(5,))
        cases = [({}, ValueError), ({'x': values, 'extra': values}, ValueError),
                 ({'x': values[:16]}, ValueError), ({'x': values[:, None]}, ValueError),
                 ({'x': values.astype(np.int32)}, TypeError), ({'x': values.astype('>f4')}, TypeError),
                 ({'x': values.tolist()}, TypeError), ({'x': unaligned}, ValueError),
                 ({'x': odd_stride}, ValueError)]
        for inputs, error in cases:
            with self.subTest(inputs=list(inputs), error=error):
                with self.assertRaises(error): native(**inputs, outputs=(output,))
                np.testing.assert_array_equal(output, -123)
        np.testing.assert_array_equal(native(x=values)[0], values * 2 + 1)

    def test_output_and_workspace_contracts(self):
        native = self.pointwise()
        values = np.ones(17, np.float32)
        readonly = np.empty(17, np.float32)
        readonly.flags.writeable = False
        unaligned = np.ndarray((17,), dtype=np.float32, buffer=np.empty(69, np.uint8), offset=1)
        for outputs in ((), (values, values), (np.empty(16, np.float32),),
                        (np.empty(17, np.float64),), (readonly,), (unaligned,),
                        (np.empty(34, np.float32)[::2],)):
            with self.assertRaises(ValueError): native(x=values, outputs=outputs)
        size = max(native.workspace_bytes + 8, 128)
        scratch = np.empty(size, np.uint8)
        scratch.flags.writeable = False
        for workspace in (scratch, np.empty(size * 2, np.uint8)[::2],
                          np.empty(size, object), np.empty(size, [('value', object)]),
                          np.ndarray((size,), dtype=np.uint8, buffer=np.empty(size + 4, np.uint8), offset=1)):
            with self.assertRaises(ValueError): native(x=values, workspace=workspace)
        if native.workspace_bytes:
            with self.assertRaises(ValueError): native(x=values, workspace=np.empty(native.workspace_bytes - 1, np.uint8))
        workspace = np.empty(size, [('value', 'u4')])
        np.testing.assert_array_equal(native(x=values, workspace=workspace)[0], 3)

    def test_subclasses_are_explicitly_rejected(self):
        class Array(np.ndarray): pass
        native = self.pointwise()
        values = np.ones(17, np.float32)
        for args in ({'x': values.view(Array)},
                     {'x': values, 'outputs': (np.empty_like(values).view(Array),)},
                     {'x': values, 'workspace': np.empty(native.workspace_bytes, np.uint8).view(Array)}):
            with self.assertRaisesRegex(TypeError, 'plain numpy'): native(**args)

    def test_inplace_partial_alias_and_workspace_alias(self):
        for backend in ('llvm', 'c'):
            native = self.pointwise(backend)
            values = np.arange(18, dtype=np.float32)
            expected = values[:17].copy() * 2 + 1
            native(x=values[:17], outputs=(values[:17],))
            np.testing.assert_array_equal(values[:17], expected)
            with self.assertRaises(ValueError): native(x=values[:17], outputs=(values[1:],))
            with self.assertRaises(ValueError): native(x=values[:17], workspace=values.view(np.uint8))
            readonly = values[:17].view()
            readonly.flags.writeable = False
            expected = readonly.copy() * 2 + 1
            native(x=readonly, outputs=(values[:17],))
            np.testing.assert_array_equal(values[:17], expected)

    def test_exact_alias_fallback_allows_disjoint_strided_spans(self):
        x = input_tensor('x', (8,))
        for backend in ('llvm', 'c'):
            native = self.build(Kernel('native_ordinary_holes', x.sum()), backend)
            storage = np.arange(16, dtype=np.float32)
            values, output = storage[::2], storage[1:2].reshape(())
            expected = values.sum()
            self.assertFalse(np.shares_memory(values, output))
            native(x=values, outputs=(output,))
            self.assertEqual(output, expected)
            matrix = input_tensor('x', (4, 4))
            transpose = self.build(Kernel('native_ordinary_transpose', matrix.T), backend)
            with self.assertRaises(ValueError): transpose(x=storage.reshape(4, 4), outputs=(storage.reshape(4, 4),))

    def test_metadata_mutation_in_target_callback_is_rejected(self):
        native = self.pointwise()
        check = native.executable._check_target
        for change in ('shape', 'dtype', 'stride', 'writable', 'resize'):
            values = np.arange(17, dtype=np.float32)
            output = np.full(17, -99, np.float32)
            def mutate():
                check()
                if change == 'shape': values.shape = (1, 17)
                elif change == 'dtype': values.dtype = np.int32
                elif change == 'stride': values.strides = (0,)
                elif change == 'writable': values.flags.writeable = False
                else: values.resize(1024, refcheck=False)
            with patch.object(native.executable, '_check_target', side_effect=mutate):
                with self.assertRaisesRegex(ValueError, 'metadata'): native(x=values, outputs=(output,))
            np.testing.assert_array_equal(output, -99)

    def test_binding_mutations_and_target_failures_do_not_write(self):
        native = self.pointwise()
        values, output = np.ones(17, np.float32), np.full(17, -99, np.float32)
        executable = native.executable
        for name, value in [('kernel', Kernel('replacement', input_tensor('x', (17,)) + 2)),
                            ('_call', lambda *args: 0), ('workspace_bytes', executable.workspace_bytes + 4)]:
            with patch.object(executable, name, value):
                with self.assertRaisesRegex(ValueError, 'binding'): native(x=values, outputs=(output,))
            np.testing.assert_array_equal(output, -99)
        with patch.object(executable, '_check_target', side_effect=ValueError('target failure')):
            with self.assertRaisesRegex(ValueError, 'target failure'): native(x=values, outputs=(output,))
        original = executable.metadata['metadata']['target']
        try:
            executable.metadata['metadata']['target'] = {'features': ['not-a-real-feature']}
            with self.assertRaises(ValueError): native(x=values, outputs=(output,))
        finally: executable.metadata['metadata']['target'] = original
        np.testing.assert_array_equal(output, -99)
        np.testing.assert_array_equal(native(x=values)[0], 3)

    def test_no_retained_arrays_and_concurrent_independent_calls(self):
        native = self.pointwise()
        values = np.ones(17, np.float32)
        output, workspace = np.empty_like(values), np.empty(native.workspace_bytes, np.uint8)
        refs = [weakref.ref(a) for a in (values, output, workspace)]
        native(x=values, outputs=(output,), workspace=workspace)
        del values, output, workspace
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        def worker(index):
            for step in range(10):
                value = np.full(17, index + step, np.float32)
                np.testing.assert_array_equal(native(x=value)[0], value * 2 + 1)
        with ThreadPoolExecutor(max_workers=4) as workers: list(workers.map(worker, range(8)))

    def probe(self):
        source = Path(__file__).with_name('native_entry_probe.c')
        library = self.compiler.cache / 'ordinary-entry-probe.so'
        subprocess.run([self.compiler.identity['compiler'], *self.compiler.toolchain.flags,
            '-O2', '-std=c11', '-shared', '-fPIC', str(source), '-o', str(library)],
            check=True, capture_output=True, text=True, timeout=120)
        executable = Executable(Kernel('native_probe', input_tensor('x', (1,)) + 1), library,
                                {'metadata': {'target': None, 'workspace_bytes': 0}})
        return executable.native(self.compiler)

    def test_gil_release_status_failure_and_retry(self):
        native = self.probe()
        handle = native.executable._handle
        for name in ('aks_probe_arm', 'aks_probe_release', 'aks_probe_entered'):
            getattr(handle, name).argtypes = []
            getattr(handle, name).restype = ctypes.c_int
        handle.aks_probe_arm()
        try:
            with ThreadPoolExecutor(max_workers=1) as worker:
                future = worker.submit(native, x=np.ones(1, np.float32))
                try:
                    self.assertEqual(handle.aks_probe_entered(), 1)
                    self.assertFalse(future.done())
                finally: handle.aks_probe_release()
                np.testing.assert_array_equal(future.result(timeout=10)[0], 2)
        finally: handle.aks_probe_release()
        output = np.full(1, -99, np.float32)
        with self.assertRaisesRegex(RuntimeError, 'status 9'):
            native(x=np.full(1, -1, np.float32), outputs=(output,))
        np.testing.assert_array_equal(output, -99)
        np.testing.assert_array_equal(native(x=np.ones(1, np.float32))[0], 2)

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires SME/SVE')
    def test_arm_engines_types_tails_and_changed_lengths(self):
        target = Target.host()
        for backend in ('llvm', 'c'):
            x, y = input_tensor('x', (17, 13)), input_tensor('y', (13, 19))
            values = {'x': np.arange(221, dtype=np.float32).reshape(17, 13) / 100,
                      'y': np.arange(247, dtype=np.float32).reshape(13, 19) / 100}
            expected = values['x'].astype(np.float64) @ values['y'].astype(np.float64)
            for engine, tile in [('sme', (target.sme_bits // 32, target.sme_bits // 16, 32)),
                                 ('sve', (1, target.sve_bits // 16, 1))]:
                native = self.build(Kernel('native_ordinary_arm', x @ y), backend,
                                    schedule=Schedule(matrix_engine=engine, tile=tile))
                np.testing.assert_allclose(native(**values)[0], expected, rtol=2e-5, atol=1e-6)
                from test_target_query import NativeTargetQueryTests
                probe = NativeTargetQueryTests()
                probe.libc = ctypes.CDLL(None, use_errno=True)
                probe.libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
                probe.libc.prctl.restype = ctypes.c_int
                with probe.lengths(16, 16):
                    if target.sme_bits != 128 and engine == 'sme' or target.sve_bits != 128 and engine == 'sve':
                        with self.assertRaises(ValueError): native(**values)
                np.testing.assert_allclose(native(**values)[0], expected, rtol=2e-5, atol=1e-6)
            a, b = input_tensor('a', (17, 13), 'i8'), input_tensor('b', (13, 19), 'i8')
            av, bv = (np.arange(221) % 7 - 3).astype(np.int8).reshape(17, 13), (np.arange(247) % 5 - 2).astype(np.int8).reshape(13, 19)
            native = self.build(Kernel('native_ordinary_integer', a @ b), backend,
                schedule=Schedule(matrix_engine='sme', tile=(target.sme_bits // 32, target.sme_bits // 16, 32)))
            np.testing.assert_array_equal(native(a=av, b=bv)[0], av.astype(np.int32) @ bv.astype(np.int32))


if __name__ == '__main__': unittest.main()
