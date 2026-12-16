import ctypes
import importlib.util
import mmap
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, select, export_bundle, OperatorBundle, CpuTopology
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter


class HalfSVELoweringTests(unittest.TestCase):
    def test_independent_emitters_and_node_rounding(self):
        x = input_tensor('x', (3, 19), 'f16')
        kernel = Kernel('half_vector', ((x + 1) - x, x.cast('f32'), x.sum(1), x.max(0)))
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 32, 1)), target)
        c, ir = VectorCEmitter().emit(program), VectorLLVMEmitter().emit(program)
        for token in ('svld1uh_u32', 'svcvt_f32_f16_x', 'svcvt_f16_f32_x', 'svst1h_u32', 'svadda_f32'):
            self.assertIn(token, c)
        for token in ('llvm.masked.load.nxv4f16', 'fptrunc <vscale x 4 x float>',
                      'fpext <vscale x 4 x half>', 'llvm.masked.store.nxv4f16', 'sve.fadda'):
            self.assertIn(token, ir)
        self.assertGreaterEqual(ir.count('fptrunc <vscale x 4 x float>'), 3)
        self.assertNotIn('cblas', c + ir)
        self.assertNotIn('aarch64_pstate_sm', ir)

    def test_widths_layouts_and_rejections(self):
        for bits in (128, 256, 512, 1024, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            x = input_tensor('x', (2, 3, 7), 'f16')
            i = input_tensor('i', (5,), 'i32')
            flat = x.reshape(42)
            y = flat.scatter(i, 1., reduction='add')
            kernel = Kernel('half_composed', (x[:, ::-1, ::2], x.sum(1), y, y.gather(i),
                                              i.cast('f16'), x.cast('i8', rounding='nearest_even', saturate=True)))
            program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(2, bits // 16, 1)), target)
            self.assertTrue(VectorCEmitter().emit(program))
            self.assertTrue(VectorLLVMEmitter().emit(program))
        x = input_tensor('x', (4, 4), 'f16')
        product = x @ x
        self.assertEqual(product.dtype.value,'f32')
        lowered = lower_sve(Kernel('half_gemm',product),Schedule(matrix_engine='sve',tile=(1,64,1)),target)
        self.assertIn('svmla',VectorCEmitter().emit(lowered))
        self.assertIn('llvm.aarch64.sve.fmla',VectorLLVMEmitter().emit(lowered))
        converted = lower_sve(Kernel('half_bool', x.cast('bool')), Schedule(matrix_engine='sve', tile=(1, 64, 1)), target)
        self.assertTrue(VectorCEmitter().emit(converted))
        self.assertTrue(VectorLLVMEmitter().emit(converted))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SVE compilation')
class HalfSVENativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'fp16-sve'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.target = Target.host()
        cls.schedule = Schedule(matrix_engine='sve', tile=(2, cls.target.sve_bits // 16, 1))

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check(self, kernel, arrays, expected=None):
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            expected = kernel.interpret(**arrays) if expected is None else expected
        executables = []
        for backend in ('llvm', 'c'):
            exe = self.compiler.build(kernel.bind(arrays), backend=backend, schedule=self.schedule)
            before = {name: value.copy() for name, value in arrays.items()}
            owners = [np.full(value.size + 32, 17, value.dtype) for value in expected]
            outputs = tuple(owner[16:-16].reshape(value.shape) for owner, value in zip(owners, expected))
            workspace = np.full(exe.workspace_bytes + 128, 165, 'u1')
            actual = exe(**arrays, outputs=outputs, workspace=workspace[64:-64])
            for result, reference, owner in zip(actual, expected, owners):
                self.assertEqual(result.dtype, reference.dtype)
                np.testing.assert_array_equal(result, reference)
                if result.dtype.kind == 'f':
                    zero = (reference == 0)
                    np.testing.assert_array_equal(np.signbit(result[zero]), np.signbit(reference[zero]))
                np.testing.assert_array_equal(owner[:16], 17)
                np.testing.assert_array_equal(owner[-16:], 17)
            np.testing.assert_array_equal(workspace[:64], 165)
            np.testing.assert_array_equal(workspace[-64:], 165)
            for name, value in arrays.items(): np.testing.assert_array_equal(value, before[name])
            executables.append(exe)
        return executables

    def test_all_encodings_and_half_conversion_ties(self):
        values = np.arange(65536, dtype=np.uint16).view(np.float16)
        x = input_tensor('x', values.shape, 'f16')
        self.check(Kernel('sve_half_encodings', (x, x.cast('f32'), x.cast('f32').cast('f16'))), {'x': values})
        boundaries = np.array([0., 2**-25, 1+2**-11, -1-2**-11, 65520., -65520., np.inf, -np.inf, np.nan], 'f4')
        values = np.concatenate((boundaries, np.nextafter(boundaries, np.float32(-np.inf)),
                                 np.nextafter(boundaries, np.float32(np.inf))))
        x = input_tensor('x', values.shape)
        with np.errstate(over='ignore', invalid='ignore'):
            reference = values.astype('f2')
        self.check(Kernel('sve_half_ties', x.cast('f16')), {'x': values}, (reference,))

    def test_arithmetic_layouts_and_per_node_rounding(self):
        values = np.linspace(.125, 3, 3*34, dtype='f2').reshape(3, 34)[:, ::2]
        variants = (values.copy(), values, values.T.copy().T, values[::-1, ::-1],
                    np.broadcast_to(values[:1], values.shape))
        x = input_tensor('x', values.shape, 'f16')
        outputs = ((x + 1) - x, (x * 2 + 1).sqrt(), x / 3, abs(-x), select(x > 1, x, -x), x.T)
        kernel = Kernel('sve_half_math', outputs)
        for value in variants: self.check(kernel, {'x': value})
        value = np.array([2048., -2048., 65504., -0., 0., 2**-24] * 3, 'f2')
        x = input_tensor('x', value.shape, 'f16')
        reference = ((value.astype('f4') + 1).astype('f2').astype('f4') - value.astype('f4')).astype('f2')
        self.check(Kernel('sve_half_round_nodes', (x+1)-x), {'x': value}, (reference,))
        # A half constant must be rounded before, not after, the FP32 operation.
        self.check(Kernel('sve_half_constant', x + .333333333), {'x': value})

    def test_reductions_empty_and_composed_layouts(self):
        for shape in ((3, 17), (0, 17), (3, 0), (1, 1)):
            x = input_tensor('x', shape, 'f16')
            value = np.resize(np.array([2048, 1, -2048, -0., 0., 2], 'f2'), shape)
            kernel = Kernel('sve_half_reduce', (x.sum(0), x.sum(1), x.max(0), x.min(1), x))
            self.check(kernel, {'x': value})
        x = input_tensor('x', (2, 3, 7), 'f16')
        value = np.arange(42, dtype='f2').reshape(2, 3, 7)[:, :, ::-1]
        kernel = Kernel('sve_half_views', (x.sum(1), x[:, ::-1, ::2], (x+1).reshape(6, 7).T,
                         x.max(2).expand_dims(2).broadcast_to(2, 3, 7)))
        self.check(kernel, {'x': value})
        special = np.array([[-0., 0., np.nan], [0., -0., 1]], 'f2')
        x = input_tensor('x', special.shape, 'f16')
        self.check(Kernel('sve_half_special', (x.max(0), x.min(0), x.sum(1))), {'x': special})

    def test_integer_conversions(self):
        value = np.array([-np.inf, -65504, -129, -128.5, -2.5, -.5, -0., 0., .5, 1.5, 127.5, 255.5, np.inf, np.nan], 'f2')
        x = input_tensor('x', value.shape, 'f16')
        outputs = tuple(x.cast(dtype, rounding=mode, saturate=True) for dtype in ('i8', 'u8', 'i32')
                        for mode in ('nearest_even', 'floor', 'ceil', 'trunc'))
        self.check(Kernel('sve_half_to_integer', outputs), {'x': value})
        for dtype, numpy_type in (('i8', 'i1'), ('u8', 'u1'), ('i32', 'i4')):
            value = (np.arange(35, dtype='i8') * 2001 - 32767).astype(numpy_type)[::-1]
            x = input_tensor('x', value.shape, dtype)
            self.check(Kernel('sve_integer_to_half', x.cast('f16')), {'x': value})

    def test_gather_scatter_order_and_mutation(self):
        value = np.array([2048., -2048., -0., 3., 4., 5., 6., 7., 8.], 'f2')[::-1]
        indices = np.array([0, 0, 8, 8, 2, 2, -1, 9, 100, 1, 3, 5, 7, 2, 0, 4, 4], 'i4')
        x = input_tensor('x', value.shape, 'f16'); i = input_tensor('i', indices.shape, 'i32')
        for reduction in ('add', 'replace', 'max', 'min'):
            y = x.scatter(i, 1., reduction=reduction)
            kernel = Kernel('sve_half_scatter_' + reduction, (y, y.gather(i, other=-7), (x+1).gather(i, other=-8)))
            self.check(kernel, {'x': value, 'i': indices})
        x = input_tensor('x', (3, 17), 'f16')
        values = np.ones((3, 34), 'f2')[:, ::2]
        kernel = Kernel('sve_half_mutation', x+1)
        for exe in self.check(kernel, {'x': values}):
            for scalar in (-2, 0, 3):
                values.fill(scalar)
                np.testing.assert_array_equal(exe(x=values)[0], scalar+1)
        empty = input_tensor('x', (0,), 'f16')
        self.check(Kernel('sve_half_empty_gather', empty.gather(i, other=-3)), {'x': np.empty(0, 'f2'), 'i': indices})

    def test_parallel_aot_and_vector_instructions(self):
        from aks.pool import NativePool
        x = input_tensor('x', (33, 35), 'f16')
        kernel = Kernel('sve_half_parallel', (x+1)-x)
        values = np.full(x.shape, 2048, 'f2')
        cpus = CpuTopology.host().select(2, policy='compact')
        with NativePool(2, cpus=cpus, compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                schedule = Schedule(matrix_engine='sve', tile=self.schedule.tile, threads=2)
                exe = self.compiler.build(kernel, backend=backend, schedule=schedule, pool=pool)
                np.testing.assert_array_equal(exe(x=values)[0], 0)
                path = self.root / ('bundle-' + backend)
                export_bundle(exe, path)
                loaded = OperatorBundle(path).load(pool=pool)
                np.testing.assert_array_equal(loaded(x=values)[0], 0)
        for backend in ('llvm', 'c'):
            exe = self.compiler.build(kernel, backend=backend, schedule=self.schedule)
            objdump = Path(self.compiler.identity['compiler']).with_name('llvm-objdump')
            dump = subprocess.run([str(objdump), '-d', str(exe.library)], text=True, capture_output=True, check=True).stdout
            self.assertRegex(dump, r'fcvt\s+z\d+\.h,.*z\d+\.s')
            self.assertRegex(dump, r'fcvt\s+z\d+\.s,.*z\d+\.h')
            (self.root / ('disassembly-' + backend + '.txt')).write_text(dump)

    def test_protected_page_inputs_and_outputs(self):
        if os.environ.get('AKS_HALF_SVE_CHILD') != '1':
            result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(Path(__file__).parent),
                '-p', 'test_fp16_sve.py', '-k', 'test_protected_page_inputs_and_outputs', '-v'],
                env=dict(os.environ, AKS_HALF_SVE_CHILD='1'), text=True, capture_output=True, timeout=240)
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / 'protected-subprocess.log').write_text(result.stdout + result.stderr)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('Ran 1 test', result.stderr)
            self.assertNotIn('skipped', result.stderr)
            return
        page = mmap.PAGESIZE
        libc = ctypes.CDLL(None)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        for count in (1, 3, 15, 17, 31, 33):
            x = input_tensor('x', (count,), 'f16')
            for backend in ('llvm', 'c'):
                exe = self.compiler.build(Kernel('sve_half_protected', x+1), backend=backend, schedule=self.schedule)
                pid = os.fork()
                if pid == 0:
                    try:
                        arrays = []; regions = []
                        for _ in range(2):
                            region = mmap.mmap(-1, page*2); regions.append(region)
                            base = np.ndarray((page*2,), 'u1', buffer=region)
                            array = np.ndarray((count,), 'f2', buffer=region, offset=page-count*2)
                            array.fill(1); arrays.append(array)
                            if libc.mprotect(base.ctypes.data+page, page, 0): os._exit(2)
                        exe(x=arrays[0], outputs=(arrays[1],))
                        np.testing.assert_array_equal(arrays[1], 2)
                        os._exit(0)
                    except BaseException: os._exit(3)
                self.assertEqual(os.waitpid(pid, 0)[1], 0)


@unittest.skipUnless(importlib.util.find_spec('torch') and os.environ.get('AKS_TORCH_TESTS') == '1',
                     'requires scheduled Torch validation')
class HalfSVETorchTests(unittest.TestCase):
    def test_generated_forward_backward_dispatch_and_graph(self):
        import torch
        from aks.runtime import Compiler
        from aks.torch import register_kernel
        from aks.torch_native import NativeTorchRuntime
        with tempfile.TemporaryDirectory() as temp:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temp)) / 'fp16-sve-torch'
            compiler = Compiler(cache_dir=root)
            runtime = NativeTorchRuntime(compiler=compiler)
            schedule = Schedule(matrix_engine='sve', tile=(1, Target.host().sve_bits // 16, 1))
            x = input_tensor('x', ('m', 'n'), 'f16')
            for backend in ('llvm', 'c'):
                gradient = register_kernel('aks_half_sve::grad_' + backend, Kernel('half_sve_backward', x * 2),
                    compiler=compiler, backend=backend, schedule=schedule, native_runtime=runtime,
                    native_dispatch=True, native_grad_gate=True)
                for native in (False, True):
                    options = dict(native_runtime=runtime, native_dispatch=True, native_grad_gate=True) if native else {}
                    op = register_kernel('aks_half_sve::' + backend + str(native), Kernel('half_sve_forward', x * 2 + 1),
                        compiler=compiler, backend=backend, schedule=schedule, **options)
                    def backward(ctx, gradients): return [gradient(gradients[0])[0]]
                    op.register_autograd(backward)
                    for compiled in (False, True):
                        call = torch.compile(lambda value: op(value)[0], backend='aot_eager', fullgraph=True) if compiled else lambda value: op(value)[0]
                        value = torch.linspace(-2, 2, 7*34, dtype=torch.float16).reshape(7, 34)[:, ::2].requires_grad_()
                        actual = call(value)
                        reference = value * 2 + 1
                        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                        got = torch.autograd.grad(actual.sum(), value)[0]
                        expected = torch.autograd.grad(reference.sum(), value)[0]
                        torch.testing.assert_close(got, expected, rtol=0, atol=0)
                        with torch.no_grad(): torch.testing.assert_close(call(value), reference, rtol=0, atol=0)


if __name__ == '__main__': unittest.main()
