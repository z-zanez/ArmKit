import gc
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, bfloat16_dtype, export_bundle, OperatorBundle
from aks.bfloat16 import scalar_bits, as_bfloat16
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from aks.runtime import PreparedCall

HAS_BFLOAT = importlib.util.find_spec('ml_dtypes') is not None
NATIVE = HAS_BFLOAT and os.environ.get('AKS_NATIVE_TESTS') == '1'


def conversion_inputs():
    values = np.arange(0x7f80, dtype=np.uint16).view(bfloat16_dtype()).astype('f8')
    ties = (values[:-1] + values[1:]) / 2
    ties = np.append(ties, float.fromhex('0x1.ffp127'))
    values = np.concatenate((ties, np.nextafter(ties, 0), np.nextafter(ties, np.inf)))
    return np.concatenate((values, -values, [0., -0., np.inf, -np.inf, np.nan]))


def conversion_bits():
    lower = np.arange(0x7f80, dtype=np.uint16)
    positive = np.concatenate((lower + (lower & 1), lower, lower + 1))
    return np.concatenate((positive, positive | 0x8000, [0, 0x8000, 0x7f80, 0xff80, 0x7fc0])).astype('u2')


class BFloatDependencyTests(unittest.TestCase):
    def test_missing_extra_is_explicit(self):
        with patch.dict(sys.modules, {'ml_dtypes': None}):
            with self.assertRaisesRegex(ImportError, 'bfloat16 extra'):
                bfloat16_dtype()

    def test_independent_emitters_do_not_require_extra(self):
        x = input_tensor('x', (9,), 'bf16')
        with patch.dict(sys.modules, {'ml_dtypes': None}):
            program = lower(Kernel('bf_bits', (x + 1, x.sum(0), x.cast('f64'))))
            c, ir = CEmitter().emit(program), LLVMEmitter().emit(program)
        self.assertIn('uint16_t', c)
        self.assertIn('aks_bf16_encode', c)
        self.assertIn('zext i16', ir)
        self.assertIn('fptrunc double', ir)
        self.assertNotIn('cblas', c + ir)


@unittest.skipUnless(HAS_BFLOAT, 'requires optional ml_dtypes')
class BFloatReferenceTests(unittest.TestCase):
    def test_all_encodings_and_binary64_ties(self):
        with np.errstate(invalid='ignore'):
            values = np.arange(65536, dtype=np.uint16).view(bfloat16_dtype()).astype('f8')
        finite = ~np.isnan(values)
        bits = np.array([scalar_bits(x) for x in values], dtype=np.uint16)
        np.testing.assert_array_equal(bits[finite], np.arange(65536, dtype=np.uint16)[finite])
        values = conversion_inputs()
        expected = conversion_bits()
        got = np.array([scalar_bits(x) for x in values], dtype=np.uint16)
        np.testing.assert_array_equal(got[~np.isnan(values)], expected[~np.isnan(values)])
        np.testing.assert_array_equal(as_bfloat16(values).view('u2')[~np.isnan(values)], expected[~np.isnan(values)])

    def test_real_storage_and_prepared_signature(self):
        values = np.arange(12).astype(bfloat16_dtype()).reshape(3, 4)
        x = input_tensor('x', values.shape, 'bf16')
        kernel = Kernel('bf_type', x + 1)
        kernel.bind({'x': values})
        for dtype in (np.uint16, 'V2', np.float16):
            with self.assertRaises(TypeError): kernel.bind({'x': values.view(dtype)})
        original = PreparedCall._signature(values)
        values.dtype = 'V2'
        self.assertNotEqual(PreparedCall._signature(values), original)

    def test_per_node_rounding_and_accumulation(self):
        values = np.array([[256, 1, -256, 0], [1, 2, 3, 4]], dtype=bfloat16_dtype())
        x = input_tensor('x', values.shape, 'bf16')
        outputs = Kernel('bf_nodes', ((x + 1) - x, x.sum(1), x @ x.T)).interpret(x=values)
        expected = ((values.astype('f4') + 1).astype(bfloat16_dtype()).astype('f4') - values.astype('f4')).astype(bfloat16_dtype())
        np.testing.assert_array_equal(outputs[0].view('u2'), expected.view('u2'))
        self.assertEqual(outputs[1].dtype, np.float32)
        self.assertEqual(outputs[1][0], 1)
        self.assertEqual(outputs[2].dtype, np.float32)


@unittest.skipUnless(NATIVE, 'requires scheduled BF16 compilation')
class BFloatNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'bf16'
        cls.compiler = Compiler(cache_dir=cls.root)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check(self, kernel, arrays):
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            reference = kernel.interpret(**arrays)
        results = []
        for backend in ('llvm', 'c'):
            exe = self.compiler.build(kernel.bind(arrays), backend=backend)
            actual = exe(**arrays)
            for got, want in zip(actual, reference):
                self.assertEqual(got.dtype, want.dtype)
                if got.dtype == bfloat16_dtype():
                    with np.errstate(invalid='ignore'):
                        valid = ~np.isnan(want.astype('f4'))
                        np.testing.assert_array_equal(np.isnan(got.astype('f4')), ~valid)
                    np.testing.assert_array_equal(got.view('u2')[valid], want.view('u2')[valid])
                else:
                    np.testing.assert_allclose(got, want, rtol=2e-6, atol=2e-6, equal_nan=True)
            results.append(exe)
        return results

    def test_encodings_and_conversion_ties(self):
        values = np.arange(65536, dtype=np.uint16).view(bfloat16_dtype())
        x = input_tensor('x', values.shape, 'bf16')
        self.check(Kernel('bf_encodings', (x, x.cast('f32'), x.cast('f64'), x.cast('f32').cast('bf16'))), {'x': values})
        values = conversion_inputs()
        x = input_tensor('x', values.shape, 'f64')
        for exe in self.check(Kernel('bf_ties', x.cast('bf16')), {'x': values}):
            np.testing.assert_array_equal(exe(x=values)[0].view('u2')[:-1], conversion_bits()[:-1])

    def test_scalar_math_and_strided_views(self):
        from aks import select
        values = np.linspace(.125, 3, 90).astype(bfloat16_dtype()).reshape(5, 18)[:, ::-2]
        x = input_tensor('x', values.shape, 'bf16')
        self.check(Kernel('bf_math', ((x * 2 + 1).sqrt(), x.exp(), x.log(), x.tanh(), abs(x),
            x.sum(0), x.max(1), x.min(0), x.T, x.cast('i8', rounding='nearest_even', saturate=True),
            x.cast('bool'), select(x > 1, x, -x), (x + 1) - x)), {'x': values})

    def test_extrema_special_and_empty(self):
        values = np.array([[0., -0., np.nan, np.inf], [-0., -0., 1., -np.inf]], dtype=bfloat16_dtype())
        x = input_tensor('x', values.shape, 'bf16')
        self.check(Kernel('bf_special', (x.max(0), x.min(0), x / 2, x.cast('bool'))), {'x': values})
        for shape in ((0, 3), ()):
            x = input_tensor('x', shape, 'bf16')
            self.check(Kernel('bf_empty', x + 1), {'x': np.zeros(shape, bfloat16_dtype())})

    def test_gather_ordered_scatter_and_shapes(self):
        values = np.arange(9).astype(bfloat16_dtype())
        x, i = input_tensor('x', (9,), 'bf16'), input_tensor('i', (5,), 'i32')
        self.check(Kernel('bf_index', (x.gather(i, other=-1), x.scatter(i, 1., reduction='add'),
            x.scatter(i, -1., reduction='min'), x.reshape((3, 3)).T)),
            {'x': values, 'i': np.array([0, 0, 8, -1, 20], np.int32)})

    def test_fp32_matmul_and_cancellation(self):
        rng = np.random.default_rng(926)
        for m, n, k in ((3, 7, 5), (1, 1, 0), (0, 3, 5)):
            a, b = input_tensor('a', (m, k), 'bf16'), input_tensor('b', (k, n), 'bf16')
            self.check(Kernel('bf_product', a @ b), {'a': rng.normal(size=(m, k)).astype(bfloat16_dtype()),
                                                  'b': rng.normal(size=(k, n)).astype(bfloat16_dtype())})
        x = input_tensor('x', (1, 3), 'bf16')
        self.check(Kernel('bf_cancel', x.sum(1)), {'x': np.array([[256, 1, -256]], bfloat16_dtype())})

    def test_checked_entry_aot_and_metadata_mutation(self):
        x = input_tensor('x', (11,), 'bf16')
        values = np.arange(11).astype(bfloat16_dtype())
        for exe in self.check(Kernel('bf_guard', x + 1), {'x': values}):
            native = exe.native(self.compiler)
            np.testing.assert_array_equal(native(x=values)[0].astype('f4'), np.arange(11) + 1)
            path = self.root / ('bundle-' + exe.metadata['metadata']['backend'])
            export_bundle(exe, path)
            loaded = OperatorBundle(path).load()
            np.testing.assert_array_equal(loaded(x=values)[0].view('u2'), exe(x=values)[0].view('u2'))
            call = exe.prepare(x=values)
            values.dtype = 'V2'
            with self.assertRaisesRegex(ValueError, 'metadata changed'): call()
            with self.assertRaises((TypeError, ValueError)): native(x=values)
            values.dtype = bfloat16_dtype()
            output = call.outputs[0]
            output.dtype = 'V2'
            with self.assertRaisesRegex(ValueError, 'metadata changed'): call()

    def test_protected_page_tail(self):
        if os.environ.get('AKS_BFLOAT_PROTECTED_CHILD') != '1':
            result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(Path(__file__).parent),
                '-p', 'test_bfloat16.py', '-k', 'test_protected_page_tail', '-v'],
                env=dict(os.environ, AKS_BFLOAT_PROTECTED_CHILD='1'), capture_output=True, text=True, timeout=180)
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / 'protected.log').write_text(result.stdout + result.stderr)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn('skipped', result.stderr)
            return
        import ctypes
        import mmap
        page = mmap.PAGESIZE
        with mmap.mmap(-1, 2 * page) as region:
            base = np.ndarray((page * 2,), 'u1', buffer=region)
            values = np.ndarray((17,), bfloat16_dtype(), buffer=region, offset=page - 34)
            values.fill(2)
            libc = ctypes.CDLL(None)
            libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            self.assertEqual(libc.mprotect(base.ctypes.data + page, page, 0), 0)
            x = input_tensor('x', values.shape, 'bf16')
            self.check(Kernel('bf_protected', x + 1), {'x': values})


@unittest.skipUnless(NATIVE and os.environ.get('AKS_TORCH_TESTS') == '1', 'requires scheduled Torch BF16 tests')
class BFloatInteropTests(unittest.TestCase):
    def test_dlpack_strides_readonly_and_ownership(self):
        from aks import DLPackRuntime
        from aks.runtime import Compiler
        import torch
        with tempfile.TemporaryDirectory() as temp:
            compiler = Compiler(cache_dir=Path(os.environ.get('AKS_TEST_ARTIFACTS', temp)) / 'bf16-dlpack')
            runtime = DLPackRuntime(compiler=compiler)
            owner = np.arange(30).astype(bfloat16_dtype())
            ref = weakref.ref(owner)
            values = owner.reshape(5, 6)[:, ::-2]
            tensor = runtime.from_buffer(values)
            self.assertEqual(tensor.dtype, (4, 16, 1))
            self.assertEqual(tensor.numpy().ctypes.data, values.ctypes.data)
            np.testing.assert_array_equal(tensor.numpy().view('u2'), values.view('u2'))
            values.flags.writeable = False
            readonly = runtime.from_buffer(values).numpy()
            with self.assertRaises(ValueError): readonly.flags.writeable = True
            view = tensor.numpy()
            del tensor, values, owner, readonly
            gc.collect()
            self.assertIsNotNone(ref())
            del view
            gc.collect()
            self.assertIsNone(ref())
            source = torch.arange(18).to(torch.bfloat16).reshape(3, 6)[:, ::2]
            x = input_tensor('x', tuple(source.shape), 'bf16')
            for backend in ('llvm', 'c'):
                exe = compiler.build(Kernel('bf_dlpack', x + 1), backend=backend)
                result = runtime.bind(exe)(x=source)[0]
                torch.testing.assert_close(torch.from_dlpack(result), source + 1)
                self.assertEqual(result.numpy().dtype, bfloat16_dtype())
                with self.assertRaises(TypeError): runtime.bind(exe)(x=source.float())

    def test_torch_python_native_and_autograd(self):
        import torch
        from aks.runtime import Compiler
        from aks.torch import register_kernel
        from aks.torch_native import NativeTorchRuntime
        with tempfile.TemporaryDirectory() as temp:
            compiler = Compiler(cache_dir=Path(os.environ.get('AKS_TEST_ARTIFACTS', temp)) / 'bf16-torch')
            runtime = NativeTorchRuntime(compiler=compiler)
            x = input_tensor('x', ('n',), 'bf16')
            for backend in ('llvm', 'c'):
                for native in (False, True):
                    options = dict(native_runtime=runtime, native_dispatch=True, native_grad_gate=True) if native else {}
                    op = register_kernel('aks_bfloat_test::' + backend + str(native), Kernel('bf_torch', x * 2),
                                         compiler=compiler, backend=backend, **options)
                    def backward(ctx, gs): return [gs[0] * 2]
                    op.register_autograd(backward)
                    for compiled in (False, True):
                        call = torch.compile(lambda a: op(a)[0], backend='aot_eager', fullgraph=True) if compiled else lambda a: op(a)[0]
                        value = torch.arange(18).to(torch.bfloat16)[::2].requires_grad_()
                        got = call(value)
                        torch.testing.assert_close(got, value * 2)
                        torch.testing.assert_close(torch.autograd.grad(got.sum(), value)[0], torch.full_like(value, 2))
                        with torch.no_grad(): torch.testing.assert_close(call(value), value * 2)


if __name__ == '__main__': unittest.main()
