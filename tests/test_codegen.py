import os
import tempfile
import unittest
import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower


class CodegenTests(unittest.TestCase):
    def test_loop_backedge_resolves_nested_result_and_constant(self):
        from aks.lowering import Instruction, LoopProgram, Value
        try:
            from llvmlite import binding
        except ImportError:
            self.skipTest('LLVM assembly verification requires llvmlite')
        for nested, count in ((True, 3), (True, 0), (False, 3)):
            iv, inner_iv = Value('outer_iv','i64'), Value('inner_iv','i64')
            acc, inner_acc = Value('outer_acc','f32'), Value('inner_acc','f32')
            result, inner_result = Value('outer_result','f32'), Value('inner_result','f32')
            one, update = Value('one','f32'), Value('update','f32')
            inner = Instruction('reduce_group',args=(update,),
                attrs=dict(iv=inner_iv,extent=count,accs=(inner_acc,),results=(inner_result,),initials=(acc,)),
                body=[Instruction('add',result=update,args=(inner_acc,one))])
            outer = Instruction('reduce_group',args=(inner_result if nested else one,),
                attrs=dict(iv=iv,extent=2,accs=(acc,),results=(result,)),body=[inner] if nested else [])
            kernel = Kernel('backedge_alias',input_tensor('a',())+1)
            program = LoopProgram(kernel,Schedule(),[
                Instruction('constant',result=one,attrs={'value':1}),outer],1)
            source = LLVMEmitter().emit(program)
            self.assertNotIn('[%inner_result,',source)
            self.assertNotIn('[%one,',source)
            binding.parse_assembly(source).verify()

    def test_both_emitters(self):
        a, b = input_tensor("a", (3, 4)), input_tensor("b", (4, 5))
        program = lower(Kernel("fused", (a @ b + 1).relu()))
        c, llvm = CEmitter().emit(program), LLVMEmitter().emit(program)
        self.assertIn("for (int64_t", c)
        self.assertIn("phi float", llvm)
        self.assertIn("select i1", llvm)
        for text in [c, llvm]:
            self.assertNotIn("cblas", text)
            self.assertNotIn("kblas", text)

    def test_no_unresolved_dimension(self):
        with self.assertRaises(ValueError): lower(Kernel("x", input_tensor("a", ("M",))))

    def test_unsupported_sme_not_silent(self):
        with self.assertRaises(NotImplementedError):
            lower(Kernel("x", input_tensor("a", (2,))), Schedule(matrix_engine="sme"))

    def test_empty_no_division_by_zero(self):
        program = lower(Kernel("x", input_tensor("a", (0, 2)) + 1))
        self.assertEqual(program.body, [])


@unittest.skipUnless(os.environ.get("AKS_NATIVE_TESTS") == "1", "requires allocated native compiler environment")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        retained = os.environ.get("AKS_TEST_ARTIFACTS")
        cls.temp = None if retained else tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=retained or cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        if cls.temp: cls.temp.cleanup()

    def check(self, kernel, inputs, *, atol=1e-5, rtol=1e-5):
        reference = kernel.interpret(**inputs)
        concrete = kernel.bind(inputs)
        for backend in ["c", "llvm"]:
            with self.subTest(backend=backend):
                compiled = self.compiler.build(concrete, backend=backend)
                actual = compiled(**inputs)
                for got, ref in zip(actual, reference):
                    if got.dtype.kind in "iub": np.testing.assert_array_equal(got, ref)
                    else: np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol, equal_nan=True)
                reused = self.compiler.build(concrete, backend=backend)
                self.assertEqual(compiled.library, reused.library)
        return compiled

    def test_matmul_epilogue(self):
        for dtype in ["f32", "f64", "i8", "u8", "i32"]:
            a, b = input_tensor("a", ("M", "K"), dtype), input_tensor("b", ("K", "N"), dtype)
            bias = input_tensor("bias", ("N",), a.dtype.accumulator)
            x = np.arange(15).reshape(3, 5).astype(a.dtype.numpy_name)
            y = np.arange(20).reshape(5, 4).astype(b.dtype.numpy_name)
            z = np.arange(4).astype(bias.dtype.numpy_name)
            self.check(Kernel("mm", (a @ b + bias).relu()), {"a": x, "b": y, "bias": z})

    def test_nested_reductions(self):
        a = input_tensor("a", (3, 4, 5))
        x = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
        self.check(Kernel("nested", a.sum(2).sum(1)), {"a": x})

    def test_math_and_broadcast(self):
        a = input_tensor("a", (3, 4))
        x = np.linspace(.2, 1.5, 12, dtype=np.float32).reshape(3, 4)
        e = a.exp()
        self.check(Kernel("math", (e / e.sum(-1, True), a.log(), a.sqrt(), a.tanh())), {"a": x})

    def test_strides(self):
        a = input_tensor("a", (3, 4))
        x = np.arange(24, dtype=np.float32).reshape(3, 8)[:, ::-2]
        self.check(Kernel("strided", a.T * 2 - 1), {"a": x})

    def test_empty(self):
        a, b = input_tensor("a", (3, 0)), input_tensor("b", (0, 4))
        self.check(Kernel("empty_mm", a @ b), {"a": np.zeros((3, 0), np.float32), "b": np.zeros((0, 4), np.float32)})
        self.check(Kernel("empty", a + 1), {"a": np.zeros((3, 0), np.float32)})

    def test_cast(self):
        for src in ["i8", "u8", "i32", "f32", "f64"]:
            a = input_tensor("a", (7,), src)
            x = np.arange(7).astype(a.dtype.numpy_name)
            for dst in ["f32", "f64"]:
                self.check(Kernel("cast", a.cast(dst)), {"a": x})

    def test_wraparound(self):
        for dtype in ["i8", "u8", "i32"]:
            a = input_tensor("a", (3,), dtype)
            maximum = np.iinfo(a.dtype.numpy_name).max
            x = np.array([maximum, maximum - 1, 1], dtype=a.dtype.numpy_name)
            self.check(Kernel("wrap", a * 2 + 1), {"a": x})

    def test_scalar(self):
        a = input_tensor("a", ())
        self.check(Kernel("scalar", a * 2), {"a": np.array(3, np.float32)})

    def test_alias_rejection(self):
        a = input_tensor("a", (3,))
        x = np.arange(3, dtype=np.float32)
        executable = self.check(Kernel("alias", a + 1), {"a": x})
        executable(a=x, outputs=(x,))
        np.testing.assert_array_equal(x, np.arange(3) + 1)
        storage = np.arange(4, dtype=np.float32)
        with self.assertRaises(ValueError): executable(a=storage[:-1], outputs=(storage[1:],))
        matrix = input_tensor("matrix", (3, 3))
        for backend in ("c", "llvm"):
            transposed = self.compiler.build(Kernel("alias_transpose", matrix.T), backend=backend)
            value = np.arange(9, dtype=np.float32).reshape(3, 3)
            with self.assertRaises(ValueError): transposed(matrix=value, outputs=(value,))
            multiple = self.compiler.build(Kernel("alias_multi", (a + 1, a * 2)), backend=backend)
            with self.assertRaises(ValueError): multiple(a=x, outputs=(x, np.empty_like(x)))

    def test_jit_reuses(self):
        from aks.runtime import JITKernel
        a = input_tensor("a", ("N",))
        jit = JITKernel(Kernel("dynamic", a + 1), compiler=self.compiler)
        for n in [3, 7, 3]:
            x = np.arange(n, dtype=np.float32)
            np.testing.assert_array_equal(jit(a=x)[0], x + 1)
        self.assertEqual(len(jit.specializations), 2)

    def test_concurrent_compilation_and_calls(self):
        from concurrent.futures import ThreadPoolExecutor
        a = input_tensor("a", (37,))
        kernel = Kernel("concurrent", a * 3 + 7)
        def work(index):
            executable = self.compiler.build(kernel)
            x = np.arange(37, dtype=np.float32) + index
            np.testing.assert_array_equal(executable(a=x)[0], x * 3 + 7)
            return str(executable.library)
        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = list(pool.map(work, range(12)))
        self.assertEqual(len(set(paths)), 1)

    def test_aot_c_caller(self):
        from pathlib import Path
        import subprocess
        a = input_tensor("a", (4,))
        for backend in ["c", "llvm"]:
            executable = self.compiler.build(Kernel("aot", a * 2 + 1), backend=backend)
            with tempfile.TemporaryDirectory() as temporary:
                source = Path(temporary) / "caller.c"
                binary = Path(temporary) / "caller"
                source.write_text('#include <stdint.h>\n'
                    'extern int aks_kernel(void **, void **, const int64_t *, void *);\n'
                    'int main(void) { float a[4]={1,2,3,4}, b[4]={0};\n'
                    'void *in[]={a}, *out[]={b}; int64_t s[]={1};\n'
                    'if(aks_kernel(in,out,s,0)) return 1;\n'
                    'for(int i=0;i<4;i++) if(b[i] != 2*a[i]+1) return 2; return 0; }\n')
                subprocess.run([self.compiler.identity["compiler"], *self.compiler.toolchain.flags,
                                str(source), str(executable.library),
                                '-Wl,-rpath,' + str(executable.library.parent), '-o', str(binary)],
                               check=True, capture_output=True, text=True)
                subprocess.run([str(binary)], check=True, capture_output=True, text=True)

    def test_special_values(self):
        a = input_tensor("a", (5,))
        x = np.array([np.nan, np.inf, -np.inf, -0., 1.], np.float32)
        with np.errstate(invalid="ignore"):
            self.check(Kernel("special", (a * 0, a.relu())), {"a": x})


if __name__ == "__main__": unittest.main()
