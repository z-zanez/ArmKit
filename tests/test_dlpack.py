import ctypes as ct
import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import DLPackRuntime, Kernel, Schedule, CpuTopology, input_tensor, export_bundle, OperatorBundle
from aks.dlpack import _request_capsule


class NegotiationTests(unittest.TestCase):
    def test_old_and_new_protocol(self):
        class Old:
            def __dlpack_device__(self): return (1, 0)
            def __dlpack__(self, stream=None): return 'old'
        class New(Old):
            def __dlpack__(self, *, max_version=None): return max_version
        self.assertEqual(_request_capsule(Old(), 'auto'), 'old')
        self.assertEqual(_request_capsule(New(), 'auto'), (1, 0))
        self.assertIsNone(_request_capsule(New(), 'legacy'))
        self.assertEqual(_request_capsule(New(), 'versioned'), (1, 0))
        with self.assertRaises(ValueError): _request_capsule(New(), 'invalid')

    def test_no_retry_of_producer_exception(self):
        calls = []
        class Broken:
            def __dlpack_device__(self): return (1, 0)
            def __dlpack__(self, **kwargs):
                calls.append(kwargs)
                raise TypeError('producer failure')
        with self.assertRaisesRegex(TypeError, 'producer failure'):
            _request_capsule(Broken(), 'auto')
        self.assertEqual(calls, [{'max_version': (1, 0)}])

    def test_device_rejected_before_export_and_uninspectable(self):
        class Device:
            def __dlpack_device__(self): return (2, 0)
            def __dlpack__(self): raise AssertionError('must not export')
        with self.assertRaises(BufferError): _request_capsule(Device(), 'auto')
        class Legacy(Device):
            def __dlpack_device__(self): return (1, 0)
            def __dlpack__(self): return 'legacy'
        with patch('aks.dlpack.inspect.signature', side_effect=ValueError):
            self.assertEqual(_request_capsule(Legacy(), 'auto'), 'legacy')


class Device(ct.Structure):
    _fields_ = [('kind', ct.c_int32), ('index', ct.c_int32)]
class DType(ct.Structure):
    _fields_ = [('code', ct.c_uint8), ('bits', ct.c_uint8), ('lanes', ct.c_uint16)]
class Tensor(ct.Structure):
    _fields_ = [('data', ct.c_void_p), ('device', Device), ('ndim', ct.c_int32), ('dtype', DType),
                ('shape', ct.POINTER(ct.c_int64)), ('strides', ct.POINTER(ct.c_int64)), ('offset', ct.c_uint64)]
class Version(ct.Structure):
    _fields_ = [('major', ct.c_uint32), ('minor', ct.c_uint32)]
class Managed(ct.Structure): pass
class Versioned(ct.Structure): pass
LegacyDeleter = ct.CFUNCTYPE(None, ct.POINTER(Managed))
VersionedDeleter = ct.CFUNCTYPE(None, ct.POINTER(Versioned))
Managed._fields_ = [('tensor', Tensor), ('ctx', ct.c_void_p), ('deleter', LegacyDeleter)]
Versioned._fields_ = [('version', Version), ('ctx', ct.c_void_p), ('deleter', VersionedDeleter),
                     ('flags', ct.c_uint64), ('tensor', Tensor)]
capsule_new = ct.pythonapi.PyCapsule_New
capsule_new.argtypes, capsule_new.restype = [ct.c_void_p, ct.c_char_p, ct.c_void_p], ct.py_object
capsule_pointer = ct.pythonapi.PyCapsule_GetPointer
capsule_pointer.argtypes, capsule_pointer.restype = [ct.py_object, ct.c_char_p], ct.c_void_p
capsule_rename = ct.pythonapi.PyCapsule_SetName
capsule_rename.argtypes, capsule_rename.restype = [ct.py_object, ct.c_char_p], ct.c_int


class Fixture:
    def __init__(self, *, versioned=True, shape=(6,), strides=None, offset=0, flags=0):
        self.data = np.arange(128, dtype='f4')
        self.shape = (ct.c_int64 * len(shape))(*shape)
        self.strides = None if strides is None else (ct.c_int64 * len(shape))(*strides)
        self.calls = 0
        def delete(pointer): self.calls += 1
        tensor = Tensor(self.data.ctypes.data, Device(1, 0), len(shape), DType(2, 32, 1),
                        self.shape, self.strides, offset)
        if versioned:
            self.delete = VersionedDeleter(delete)
            self.managed = Versioned(Version(1, 0), None, self.delete, flags, tensor)
            self.name = b'dltensor_versioned'
        else:
            self.delete = LegacyDeleter(delete)
            self.managed = Managed(tensor, None, self.delete)
            self.name = b'dltensor'

    def capsule(self): return capsule_new(ct.addressof(self.managed), self.name, None)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native compilation')
class DLPackNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'dlpack'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.runtime = DLPackRuntime(compiler=cls.compiler)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_numpy_layouts_types_mutation_and_ownership(self):
        for dtype in ('f2', 'f4', 'f8', 'i1', 'u1', 'i2', 'u2', 'i4', 'u4', 'i8', 'u8', 'c8', 'c16', '?'):
            value = np.arange(30).astype(dtype).reshape(5, 6)
            for view in (value, value.T, value[::-1, ::-2], value[:0], value[0, 0:1].reshape(())):
                imported = self.runtime.from_buffer(view)
                array = imported.numpy()
                self.assertEqual(array.ctypes.data, view.ctypes.data)
                self.assertEqual(array.strides, view.strides)
                np.testing.assert_array_equal(array, view)
                if array.size: array.flat[0] = 1
                np.testing.assert_array_equal(array, view)
                np.testing.assert_array_equal(imported.copy().numpy(), view)
        value = np.arange(8, dtype='f4')
        ref = weakref.ref(value)
        imported = self.runtime.from_dlpack(value)
        array = imported.numpy()
        del value, imported
        gc.collect()
        self.assertIsNotNone(ref())
        np.testing.assert_array_equal(array, np.arange(8))
        del array
        gc.collect()
        self.assertIsNone(ref())

    def test_readonly_versioned_and_copy_policy(self):
        value = np.arange(12, dtype='f4')
        value.flags.writeable = False
        imported = self.runtime.from_buffer(value)
        self.assertTrue(imported.readonly)
        with self.assertRaises(ValueError): imported.numpy().flags.writeable = True
        with self.assertRaises(BufferError): imported.__dlpack__()
        roundtrip = self.runtime.from_dlpack(imported, copy=False)
        self.assertTrue(roundtrip.readonly)
        copied = self.runtime.from_capsule(imported.__dlpack__(max_version=(1, 0), copy=True))
        self.assertFalse(copied.readonly)
        self.assertTrue(copied.metadata['copied'])
        self.assertNotEqual(copied.numpy().ctypes.data, value.ctypes.data)
        with self.assertRaises(BufferError):
            self.runtime.from_capsule(imported.__dlpack__(max_version=(1, 0), copy=True), copy=False)
        shared = self.runtime.from_dlpack(copied, copy=False)
        self.assertEqual(shared.numpy().ctypes.data, copied.numpy().ctypes.data)
        for kwargs in ({'stream': 1}, {'dl_device': (2, 0)}):
            with self.assertRaises(BufferError): imported.__dlpack__(**kwargs)
        for kwargs in ({'copy': 1}, {'max_version': (True, 0)}, {'max_version': (-1, 0)}):
            with self.assertRaises(TypeError): imported.__dlpack__(**kwargs)

    def test_capsule_consumption_exactly_once_and_view_lease(self):
        for versioned in (False, True):
            f = Fixture(versioned=versioned)
            capsule = f.capsule()
            tensor = self.runtime.from_capsule(capsule)
            with self.assertRaises(ValueError): self.runtime.from_capsule(capsule)
            view = tensor.numpy()
            del capsule, tensor
            gc.collect()
            self.assertEqual(f.calls, 0)
            del view
            gc.collect()
            self.assertEqual(f.calls, 1)

    def test_export_capsule_abandonment_and_foreign_thread_release(self):
        for versioned in (False, True):
            value = np.arange(7, dtype='f4')
            ref = weakref.ref(value)
            tensor = self.runtime.from_buffer(value)
            capsule = tensor.__dlpack__(max_version=(1, 0) if versioned else None)
            del tensor, value
            gc.collect()
            self.assertIsNotNone(ref())
            del capsule
            gc.collect()
            self.assertIsNone(ref())
            value = np.arange(7, dtype='f4'); ref = weakref.ref(value)
            capsule = self.runtime.from_buffer(value).__dlpack__(max_version=(1, 0) if versioned else None)
            name = b'dltensor_versioned' if versioned else b'dltensor'
            raw = ct.cast(capsule_pointer(capsule, name), ct.POINTER(Versioned if versioned else Managed))
            capsule_rename(capsule, b'used_dltensor_versioned' if versioned else b'used_dltensor')
            deleter = raw.contents.deleter
            del value, capsule
            worker = threading.Thread(target=lambda: deleter(raw))
            worker.start(); worker.join(10)
            self.assertFalse(worker.is_alive())
            gc.collect()
            self.assertIsNone(ref())

    def test_offsets_negative_zero_strides_empty_and_scalar(self):
        for shape, strides, offset in (((4,), (-2,), 24), ((2, 3), (0, 1), 8), ((), None, 12), ((0,), None, 0)):
            f = Fixture(shape=shape, strides=strides, offset=offset)
            tensor = self.runtime.from_capsule(f.capsule())
            expected = np.ndarray(shape, 'f4', buffer=f.data, offset=offset,
                                  strides=None if strides is None else tuple(s*4 for s in strides))
            np.testing.assert_array_equal(tensor.numpy(), expected)
            np.testing.assert_array_equal(tensor.copy().numpy(), expected)
            del tensor
            self.assertEqual(f.calls, 1)
        f = Fixture(shape=(0,)); f.managed.tensor.data = None
        value = self.runtime.from_capsule(f.capsule())
        self.assertEqual(value.numpy().shape, (0,))

    def test_invalid_metadata_release_before_access(self):
        mutations = [lambda p: setattr(p.version, 'major', 2), lambda p: setattr(p, 'flags', 4),
            lambda p: setattr(p.tensor.device, 'kind', 2), lambda p: setattr(p.tensor.device, 'index', 1),
            lambda p: setattr(p.tensor, 'ndim', -1), lambda p: setattr(p.tensor, 'ndim', 65),
            lambda p: setattr(p.tensor, 'shape', None), lambda p: setattr(p.tensor.dtype, 'lanes', 2),
            lambda p: setattr(p.tensor.dtype, 'bits', 4), lambda p: setattr(p.tensor, 'data', None),
            lambda p: setattr(p.tensor, 'offset', 2**64-1)]
        for mutate in mutations:
            f = Fixture(); mutate(f.managed)
            with self.assertRaises(BufferError): self.runtime.from_capsule(f.capsule())
            self.assertEqual(f.calls, 1)
        for shape, strides in (((-1,), None), ((2**62,), None), ((4,), (2**62,)), ((4,), (-2**62,))):
            f = Fixture(shape=shape, strides=strides)
            with self.assertRaises(BufferError): self.runtime.from_capsule(f.capsule())
            self.assertEqual(f.calls, 1)
        for value in (np.ones(8, dtype='>f4'), np.ones(4, dtype=object),
                      np.ndarray((2,), dtype='f4', buffer=bytearray(20), strides=(3,))):
            with self.assertRaises(BufferError): self.runtime.from_buffer(value)

    def test_minor_version_and_null_deleter(self):
        f = Fixture(); f.managed.version.minor = 99
        tensor = self.runtime.from_capsule(f.capsule())
        np.testing.assert_array_equal(tensor.numpy(), np.arange(6))
        del tensor
        self.assertEqual(f.calls, 1)
        f = Fixture(); f.managed.deleter = VersionedDeleter()
        tensor = self.runtime.from_capsule(f.capsule())
        del tensor
        self.assertEqual(f.calls, 0)

    def test_torch_and_bfloat16_roundtrip(self):
        import torch
        for dtype in (torch.float16, torch.float32, torch.bfloat16, torch.int8, torch.bool):
            value = torch.arange(30).to(dtype).reshape(5, 6)[:, ::2]
            tensor = self.runtime.from_dlpack(value)
            result = torch.from_dlpack(tensor)
            self.assertEqual(result.data_ptr(), value.data_ptr())
            self.assertTrue(torch.equal(result, value))
            copied = torch.from_dlpack(tensor.copy())
            self.assertTrue(torch.equal(copied, value))
            self.assertNotEqual(copied.data_ptr(), value.data_ptr())
            if dtype == torch.bfloat16:
                self.assertEqual(tensor.dtype, (4, 16, 1))
                if importlib.util.find_spec('ml_dtypes'):
                    from aks import bfloat16_dtype
                    self.assertEqual(tensor.numpy().dtype, bfloat16_dtype())
                    np.testing.assert_array_equal(tensor.numpy().astype('f4'), value.float().numpy())
                else:
                    with self.assertRaises(ImportError): tensor.numpy()
        tracked = torch.ones(4, requires_grad=True)
        with self.assertRaises(RuntimeError): self.runtime.from_dlpack(tracked)
        conjugate = torch.ones(4, dtype=torch.complex64).conj()
        with self.assertRaises(RuntimeError): self.runtime.from_dlpack(conjugate)

    def test_serial_prepared_guards_and_lifetime(self):
        import torch
        x = input_tensor('x', (3, 7), 'f32')
        for backend in ('c', 'llvm'):
            exe = self.compiler.build(Kernel('dlpack_pointwise', x + 2), backend=backend)
            bound = self.runtime.bind(exe)
            value = torch.arange(42, dtype=torch.float32).reshape(3, 14)[:, ::2]
            target = torch.empty(3, 7)
            call = bound.prepare(x=value, outputs=(target,))
            outputs = call()
            self.assertEqual(torch.from_dlpack(outputs[0]).data_ptr(), target.data_ptr())
            self.assertTrue(torch.equal(target, value+2))
            value.add_(1)
            call()
            self.assertTrue(torch.equal(target, value+2))
            del value, target
            gc.collect()
            call()
            self.assertEqual(outputs[0].numpy()[0, 0], 3)
            wrong = torch.ones(3, 7, dtype=torch.float64)
            with self.assertRaises(TypeError): bound(x=wrong)
            value = np.ones((3, 7), 'f4')
            readonly = value.copy(); readonly.flags.writeable = False
            with self.assertRaises(ValueError):
                bound(x=value, outputs=(self.runtime.from_buffer(readonly),))
            with self.assertRaises(ValueError):
                bound(x=value, outputs=(value[:, ::-1],))
            with self.assertRaises(ValueError): bound(x=value, workspace=value)
            owner = np.ones(22, 'f4')
            with self.assertRaises(ValueError):
                bound(x=owner[:-1].reshape(3, 7), outputs=(owner[1:].reshape(3, 7),))
            result = bound(x=value, outputs=(value,))[0]
            np.testing.assert_array_equal(result.numpy(), 3)
            prepared = bound.prepare(x=value)
            value.shape = (7, 3)
            with self.assertRaises(ValueError): prepared()

    def test_parallel_bundle_and_compiler_free_runtime(self):
        from aks.pool import NativePool
        x = input_tensor('x', (11, 17), 'f16')
        kernel = Kernel('dlpack_parallel', x + 1)
        cpus = CpuTopology.host().select(2, policy='compact')
        value = np.ones(x.shape, 'f2')
        with NativePool(2, cpus=cpus, compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                exe = self.compiler.build(kernel, backend=backend,
                    schedule=Schedule(matrix_engine='sve', tile=(2, 32, 1), threads=2), pool=pool)
                path = self.root / ('dlpack-bundle-' + backend)
                export_bundle(exe, path)
                loaded = OperatorBundle(path).load(pool=pool)
                bound = self.runtime.bind(loaded)
                call = bound.prepare(x=self.runtime.from_buffer(value))
                np.testing.assert_array_equal(call()[0].numpy(), 2)
        with self.assertRaises(RuntimeError): call()
        path = self.runtime.export(self.root / 'runtime-export')
        y = input_tensor('x', (10,), 'f32')
        serial = self.compiler.build(Kernel('dlpack_deployed', y + 2))
        bundle_path = self.root / 'deployed-bundle'
        export_bundle(serial, bundle_path)
        script = '''
import numpy as np, sys
from unittest.mock import patch
from aks import DLPackRuntime, OperatorBundle
with patch('subprocess.run', side_effect=AssertionError('unexpected compiler')):
    runtime = DLPackRuntime.load(sys.argv[1])
    value = np.arange(10, dtype='f4')
    result = runtime.from_dlpack(value)
    assert result.numpy().ctypes.data == value.ctypes.data
    entry = runtime.bind(OperatorBundle(sys.argv[2]).load())
    assert np.array_equal(entry(x=result)[0].numpy(), value + 2)
print('DLPACK_COMPILER_FREE_PASS')
'''
        result = subprocess.run([sys.executable, '-c', script, str(path), str(bundle_path)], capture_output=True, text=True, timeout=60)
        (self.root / 'compiler-free.log').write_text(result.stdout + result.stderr)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('DLPACK_COMPILER_FREE_PASS', result.stdout)
        original = (path / 'artifact.json').read_text()
        manifest = json.loads(original)
        manifest['sha256'] = '0' * 64
        (path / 'artifact.json').write_text(json.dumps(manifest))
        with self.assertRaises(ValueError): DLPackRuntime.load(path)
        (path / 'artifact.json').write_text(original)

    def test_gemm_workspace_and_output_guards(self):
        import torch
        x = input_tensor('x', (5, 7), 'f32')
        y = input_tensor('y', (7, 9), 'f32')
        for backend in ('llvm', 'c'):
            exe = self.compiler.build(Kernel('dlpack_gemm', x @ y), backend=backend,
                schedule=Schedule(matrix_engine='sme', tile=(16, 32, 4)))
            entry = self.runtime.bind(exe)
            a, b = torch.arange(35, dtype=torch.float32).reshape(5, 7), torch.ones(7, 9)
            workspace = torch.empty((exe.workspace_bytes + 3) // 4, dtype=torch.float32)
            self.assertGreater(exe.workspace_bytes, 0)
            result = entry(x=a, y=b, workspace=workspace)[0]
            np.testing.assert_array_equal(result.numpy(), (a @ b).numpy())
            with self.assertRaises(ValueError): entry(x=a, y=b, workspace=workspace[:-1])
            owner = np.empty(workspace.numel()*4 + 4, 'u1')
            with self.assertRaises(ValueError):
                entry(x=a, y=b, workspace=self.runtime.from_buffer(owner[1:]))

    def test_fork_guard(self):
        pid = os.fork()
        if pid == 0:
            try:
                self.runtime.from_buffer(np.ones(1, 'f4'))
            except RuntimeError:
                os._exit(0)
            os._exit(1)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(status, 0)

    def test_protected_page_copy_and_pointwise(self):
        if os.environ.get('AKS_DLPACK_PROTECTED_CHILD') != '1':
            result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(Path(__file__).parent),
                '-p', 'test_dlpack.py', '-k', 'test_protected_page_copy_and_pointwise', '-v'],
                env=dict(os.environ, AKS_DLPACK_PROTECTED_CHILD='1'), capture_output=True, text=True, timeout=240)
            (self.root / 'protected-subprocess.log').write_text(result.stdout + result.stderr)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('Ran 1 test', result.stderr)
            self.assertNotIn('skipped', result.stderr)
            return
        import mmap
        libc = ct.CDLL(None)
        libc.mprotect.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int]
        libc.mprotect.restype = ct.c_int
        regions = []
        page = mmap.PAGESIZE
        for dtype, name in (('f2', 'f16'), ('f4', 'f32')):
            for size in (1, 17, 33):
                region = mmap.mmap(-1, page * 2); regions.append(region)
                base = np.ndarray((page * 2,), 'u1', buffer=region)
                value = np.ndarray((size,), dtype, buffer=region, offset=page-size*np.dtype(dtype).itemsize)
                value[:] = np.arange(size)
                self.assertEqual(libc.mprotect(base.ctypes.data + page, page, 0), 0)
                try:
                    tensor = self.runtime.from_buffer(value[::-1])
                    np.testing.assert_array_equal(tensor.copy().numpy(), value[::-1])
                    x = input_tensor('x', (size,), name)
                    for backend in ('llvm', 'c'):
                        exe = self.compiler.build(Kernel('dlpack_protected', x+1), backend=backend,
                                                  schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1)))
                        output = self.runtime.bind(exe)(x=tensor)[0].numpy()
                        np.testing.assert_array_equal(output, value[::-1]+1)
                finally:
                    self.assertEqual(libc.mprotect(base.ctypes.data + page, page, 3), 0)


if __name__ == '__main__': unittest.main()
