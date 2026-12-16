import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, CpuTopology, input_tensor, bfloat16_dtype, export_bundle, OperatorBundle
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.bfloat16 import as_bfloat16

TARGET = Target('aarch64-linux-gnu', features=('sve', 'sve2'), sve_bits=512)
NATIVE = importlib.util.find_spec('ml_dtypes') is not None and os.environ.get('AKS_NATIVE_TESTS') == '1'


class BFloatSVELoweringTests(unittest.TestCase):
    def test_independent_emitters_and_explicit_rounding(self):
        x = input_tensor('x', (5, 33), 'bf16')
        program = lower_sve(Kernel('bf_vector', ((x + 1).sqrt(), x.sum(1))),
                            Schedule(matrix_engine='sve', tile=(1, 32, 1)), TARGET)
        c, ir = VectorCEmitter().emit(program), VectorLLVMEmitter().emit(program)
        self.assertIn('aks_bfloat_round', c)
        self.assertIn('svld1uh_u32', c)
        self.assertIn('svst1h_u32', c)
        self.assertIn('llvm.masked.load.nxv4i16', ir)
        self.assertIn('llvm.masked.store.nxv4i16', ir)
        self.assertIn('lshr <vscale x 4 x i32>', ir)
        self.assertNotIn('bfmopa', c + ir)

    def test_unsupported_paths_are_not_silent(self):
        x = input_tensor('x', (5, 5), 'bf16')
        for expr in (x.exp(), x.cast('f64')):
            with self.assertRaises(NotImplementedError):
                lower_sve(Kernel('unsupported', expr), Schedule(matrix_engine='sve', tile=(1, 32, 1)), TARGET)
        converted = lower_sve(Kernel('bf_bool',x.cast('bool')),Schedule(matrix_engine='sve',tile=(1,32,1)),TARGET)
        self.assertTrue(VectorCEmitter().emit(converted))
        self.assertTrue(VectorLLVMEmitter().emit(converted))

    def test_matrix_product_converts_to_fp32_accumulators(self):
        x = input_tensor('x', (5, 5), 'bf16')
        product = x @ x
        self.assertEqual(product.dtype.value, 'f32')
        program = lower_sve(Kernel('bf_matrix', product),
                            Schedule(matrix_engine='sve', tile=(2, 32, 1)), TARGET)
        c, ir = VectorCEmitter().emit(program), VectorLLVMEmitter().emit(program)
        self.assertIn('svmla', c)
        self.assertIn('llvm.aarch64.sve.fmla', ir)
        self.assertNotIn('bfmopa', c + ir)
        if importlib.util.find_spec('llvmlite'):
            from llvmlite import binding
            binding.parse_assembly(ir).verify()


@unittest.skipUnless(NATIVE, 'requires scheduled BF16 SVE compilation')
class BFloatSVENativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'bf16-sve'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check(self, kernel, arrays, rows=1):
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            expected = kernel.interpret(**arrays)
        result = []
        for backend in ('llvm', 'c'):
            exe = self.compiler.build(kernel.bind(arrays), backend=backend,
                schedule=Schedule(matrix_engine='sve', tile=(rows, self.target.sve_bits // 16, 1)))
            outputs = exe(**arrays)
            for got, want in zip(outputs, expected):
                self.assertEqual(got.dtype, want.dtype)
                if want.dtype == bfloat16_dtype():
                    with np.errstate(invalid='ignore'):
                        valid = ~np.isnan(want.astype('f4'))
                        np.testing.assert_array_equal(np.isnan(got.astype('f4')), ~valid)
                    np.testing.assert_array_equal(got.view('u2')[valid], want.view('u2')[valid])
                else:
                    np.testing.assert_allclose(got, want, rtol=2e-6, atol=2e-6, equal_nan=True)
            result.append(exe)
        return result

    def test_all_storage_bits_and_fp32_rounding(self):
        values = np.arange(65536, dtype=np.uint16).view(bfloat16_dtype())
        x = input_tensor('x', values.shape, 'bf16')
        for exe in self.check(Kernel('bf_sve_bits', (x, x.cast('f32'), x.cast('f16').cast('bf16'))), {'x': values}):
            np.testing.assert_array_equal(exe(x=values)[0].view('u2'), values.view('u2'))
        positive = np.arange(0x7f80, dtype='u2').view(bfloat16_dtype()).astype('f4')
        ties = ((positive[:-1].astype('f8') + positive[1:].astype('f8')) / 2).astype('f4')
        values = np.concatenate((ties, np.nextafter(ties, np.float32(0)), np.nextafter(ties, np.float32(np.inf))))
        x = input_tensor('x', values.shape, 'f32')
        self.check(Kernel('bf_sve_ties', x.cast('bf16')), {'x': values})

    def test_per_node_rounding_and_layouts(self):
        base = np.linspace(.125, 256, 7 * 66).astype(bfloat16_dtype()).reshape(7, 66)
        for values in (base[:, :33], base[:, ::2], base[::-1, ::-2], base[:, :33].T,
                       np.broadcast_to(base[:1, :33], (7, 33))):
            x = input_tensor('x', values.shape, 'bf16')
            self.check(Kernel('bf_sve_math', ((x + 1) - x, (x * 2 + 1).sqrt(), x / 2, abs(-x), x.sum(1),
                        x.max(0), x.min(1), x.cast('i8', rounding='nearest_even', saturate=True))), {'x': values}, rows=2)

    def test_large_integer_conversion_avoids_double_rounding(self):
        values = np.array([2**30 + 2**22 + d for d in (-129, -1, 0, 1, 129)] + [2**31 - 1], np.int32)
        values = np.concatenate((values, -values))
        x = input_tensor('x', values.shape, 'i32')
        for exe in self.check(Kernel('bf_sve_int_cast', x.cast('bf16')), {'x': values}):
            np.testing.assert_array_equal(exe(x=values)[0].view('u2'), as_bfloat16(values.astype('f8')).view('u2'))

    def test_ordered_scatter_gather_and_special(self):
        x, i = input_tensor('x', (19,), 'bf16'), input_tensor('i', (35,), 'i32')
        values = np.full(19, 256, bfloat16_dtype())
        indices = np.array([0, 0, 18, 2, -1, 20, 3] * 5, np.int32)
        scattered = x.scatter(i, 1., reduction='add')
        self.check(Kernel('bf_sve_index', (scattered, scattered.gather(i, other=-1))), {'x': values, 'i': indices})
        values = np.array([[0., -0., np.nan, np.inf], [-0., -0., 1., -np.inf]], bfloat16_dtype())
        x = input_tensor('x', values.shape, 'bf16')
        self.check(Kernel('bf_sve_special', (x.max(0), x.min(0), x / 2)), {'x': values})

    def test_parallel_bundle_and_workspace_guards(self):
        from aks.pool import NativePool
        x = input_tensor('x', (9, 33), 'bf16')
        values = np.arange(297).reshape(9, 33).astype(bfloat16_dtype())
        kernel = Kernel('bf_sve_parallel', x + 1)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='compact'), compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                exe = self.compiler.build(kernel, backend=backend, pool=pool,
                    schedule=Schedule(matrix_engine='sve', threads=2, tile=(1, self.target.sve_bits // 16, 1)))
                path = self.root / ('bundle-' + backend)
                export_bundle(exe, path)
                expected = kernel.interpret(x=values)[0]
                with patch('aks.runtime.Compiler.build', side_effect=AssertionError('unexpected AOT compilation')):
                    loaded = OperatorBundle(path).load(pool=pool)
                    np.testing.assert_array_equal(loaded(x=values)[0].view('u2'), expected.view('u2'))
                owner = np.full(exe.workspace_bytes + 128, 165, 'u1')
                exe(x=values, workspace=owner[64:-64])
                np.testing.assert_array_equal(owner[:64], 165)
                np.testing.assert_array_equal(owner[-64:], 165)
                call = exe.prepare(x=values)
                values.dtype = 'V2'
                with self.assertRaisesRegex(ValueError, 'metadata changed'): call()
                values.dtype = bfloat16_dtype()

    def test_protected_page_tail(self):
        if os.environ.get('AKS_BFLOAT_SVE_PROTECTED_CHILD') != '1':
            result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(Path(__file__).parent),
                '-p', 'test_bfloat16_sve.py', '-k', 'test_protected_page_tail', '-v'],
                env=dict(os.environ, AKS_BFLOAT_SVE_PROTECTED_CHILD='1'), capture_output=True, text=True, timeout=180)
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
            self.check(Kernel('bf_sve_protected', x + 1), {'x': values})

    @unittest.skipUnless(os.environ.get('AKS_TORCH_TESTS') == '1', 'requires scheduled Torch validation')
    def test_generated_torch_forward_backward(self):
        import torch
        from aks.torch import register_kernel
        from aks.torch_native import NativeTorchRuntime
        runtime = NativeTorchRuntime(compiler=self.compiler)
        schedule = Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 16, 1))
        x = input_tensor('x', ('m', 'n'), 'bf16')
        for backend in ('llvm', 'c'):
            grad = register_kernel('aks_bf_sve::grad_' + backend, Kernel('bf_sve_backward', x * 2),
                compiler=self.compiler, backend=backend, schedule=schedule, native_runtime=runtime,
                native_dispatch=True, native_grad_gate=True)
            for native in (False, True):
                options = dict(native_runtime=runtime, native_dispatch=True, native_grad_gate=True) if native else {}
                op = register_kernel('aks_bf_sve::' + backend + str(native), Kernel('bf_sve_forward', x * 2 + 1),
                    compiler=self.compiler, backend=backend, schedule=schedule, **options)
                def backward(ctx, gradients): return [grad(gradients[0])[0]]
                op.register_autograd(backward)
                for compiled in (False, True):
                    call = torch.compile(lambda v: op(v)[0], backend='aot_eager', fullgraph=True) if compiled else lambda v: op(v)[0]
                    value = torch.linspace(-2, 2, 7 * 34).to(torch.bfloat16).reshape(7, 34)[:, ::2].requires_grad_()
                    expected = value * 2 + 1
                    result = call(value)
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    torch.testing.assert_close(torch.autograd.grad(result.sum(), value)[0], torch.full_like(value, 2))
                    with torch.no_grad(): torch.testing.assert_close(call(value), expected, rtol=0, atol=0)


if __name__ == '__main__': unittest.main()
