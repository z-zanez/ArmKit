import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, select
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter


class VectorConversionTests(unittest.TestCase):
    def test_independent_emitters_and_explicit_policy(self):
        x = input_tensor("x", (3, 67))
        q = x.cast("i8", rounding="nearest_even", saturate=True)
        kernel = Kernel("quantize", (q, q.cast("f32")))
        target = Target("aarch64-linux-gnu", features=("sve",), sve_bits=512)
        schedule = Schedule(matrix_engine="sve", tile=(1, 32, 1))
        program = lower_sve(kernel, schedule, target)
        c, ir = VectorCEmitter().emit(program), VectorLLVMEmitter().emit(program)
        for operation in ("svrintn_f32_x", "svcvt_s32_f32_x", "svst1b_s32"):
            self.assertIn(operation, c)
        for operation in ("llvm.roundeven.nxv4f32", "llvm.aarch64.sve.fcvtzs", "llvm.masked.store.nxv4i8"):
            self.assertIn(operation, ir)
        self.assertNotIn("cblas", c + ir)
        for expression in (q.sum(1),x.cast('bool')):
            lowered = lower_sve(Kernel('converted',expression),schedule,target)
            self.assertTrue(VectorCEmitter().emit(lowered))
            self.assertTrue(VectorLLVMEmitter().emit(lowered))
        with self.assertRaises(ValueError):
            lower_sve(kernel, Schedule(matrix_engine="sve", tile=(1, 32, 1), pair_scale_groups=True), target)

    def test_typed_input_storage(self):
        target = Target("aarch64-linux-gnu", features=("sve",), sve_bits=512)
        for dtype, load in (("i8", "svld1sb_s32"), ("u8", "svld1ub_s32"), ("i32", "svld1_s32")):
            x = input_tensor("x", (3, 17), dtype)
            program = lower_sve(Kernel("load", (x + 3).cast("f32")),
                                Schedule(matrix_engine="sve", tile=(1, 32, 1)), target)
            self.assertIn(load, VectorCEmitter().emit(program))
            self.assertIn("phi <vscale x 4 x i32>", VectorLLVMEmitter().emit(program))


@unittest.skipUnless(os.environ.get("AKS_SME_TESTS") == "1", "requires allocated SVE machine")
class NativeVectorConversionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get("AKS_TEST_ARTIFACTS")
        cls.compiler = Compiler(cache_dir=str(Path(retained) / "sve-conversions") if retained else cls.temporary.name)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def check(self, kernel, arrays, vectors=2):
        schedule = Schedule(matrix_engine="sve", tile=(2, vectors * self.target.sve_bits // 32, 1))
        with np.errstate(invalid="ignore", over="ignore"):
            expected = kernel.interpret(**arrays)
        executables = []
        for backend in ("c", "llvm"):
            executable = self.compiler.build(kernel, backend=backend, schedule=schedule)
            actual = executable(**arrays)
            for result, reference in zip(actual, expected):
                np.testing.assert_array_equal(result, reference)
            executables.append(executable)
        return executables

    def test_rounding_saturation_and_nonfinite(self):
        values = np.array([-np.inf, -1e30, -2147483648., -2147483520., -256.5, -128.5, -127.5,
                           -2.5, -1.5, -.5, -0., 0., .5, 1.5, 2.5, 126.5, 127.5, 254.5,
                           255.5, 2147483520., 2147483648., 1e30, np.inf, np.nan], np.float32)
        array = np.resize(values, (3, 71))[:, ::-1]
        x = input_tensor("x", array.shape)
        outputs = tuple(x.cast(dtype, rounding=mode, saturate=True)
                        for dtype in ("i8", "u8", "i32")
                        for mode in ("nearest_even", "trunc", "floor", "ceil"))
        self.check(Kernel("round", outputs), {"x": array}, vectors=4)

    def test_integer_load_wrap_and_cast(self):
        for dtype in ("i8", "u8", "i32"):
            values = np.arange(7 * 67, dtype=np.int64).reshape(7, 67) * 100003 - 23891
            array = values.astype({"i8": np.int8, "u8": np.uint8, "i32": np.int32}[dtype])
            if dtype == "i32": array[0, :4] = [-2147483648, 2147483647, 16777217, -16777217]
            x = input_tensor("x", array.shape, dtype)
            y = x * 3 + 17
            outputs = (x.cast("f32"), y, select(x > 0, x, y), x.cast("i8"), x.cast("u8"), x.cast("i32"))
            kernel = Kernel("integer", outputs)
            for view in (array, array[::-1, ::-1]):
                self.check(kernel, {"x": view}, vectors=3)
            self.check(Kernel("transpose", x.T.cast("f32").sum(1)), {"x": array})

    def test_row_quantization_composition(self):
        rng = np.random.default_rng(614)
        array = rng.standard_normal((7, 67)).astype(np.float32)
        array[0] = 0
        x = input_tensor("x", array.shape)
        maximum = x.abs().max(1, True)
        scale = select(maximum > 0, maximum / 127., 1.)
        q = (x / scale).cast("i8", rounding="nearest_even", saturate=True)
        kernel = Kernel("row_quantization", (q, scale, q.cast("f32") * scale))
        self.check(kernel, {"x": array})
        qi = input_tensor("q", array.shape, "i8")
        si = input_tensor("s", (7, 1))
        quantized, scales, _ = kernel.interpret(x=array)
        self.check(Kernel("dequantize", (qi.cast("f32") * si).sum(0)), {"q": quantized[:, ::-1], "s": scales})

    def test_empty_scalar_and_broadcast(self):
        for shape in ((), (0,), (1,), (17,), (3, 0), (0, 17)):
            x = input_tensor("x", shape, "u8")
            scalar = input_tensor("s", (), "i8")
            kernel = Kernel("edge", (x, x.cast("f32") + scalar.cast("f32")))
            self.check(kernel, {"x": np.full(shape, 251, np.uint8), "s": np.array(-3, np.int8)})

    def test_byte_store_guards_workspace_and_inplace(self):
        x = input_tensor("x", (3, 67))
        kernel = Kernel("guards", x.cast("i8", rounding="nearest_even", saturate=True))
        values = np.arange(201, dtype=np.float32).reshape(3, 67)[:, ::-1] - 128
        for executable in self.check(kernel, {"x": values}):
            backing = np.full(values.size + 64, -91, np.int8)
            output = backing[32:-32].reshape(values.shape)
            workspace = np.full(executable.workspace_bytes + 128, 0xA5, np.uint8)
            for _ in range(2):
                executable(x=values, outputs=(output,), workspace=workspace[64:-64])
                np.testing.assert_array_equal(output, kernel.interpret(x=values)[0])
                np.testing.assert_array_equal(backing[:32], -91)
                np.testing.assert_array_equal(backing[-32:], -91)
                np.testing.assert_array_equal(workspace[:64], 0xA5)
                np.testing.assert_array_equal(workspace[-64:], 0xA5)
                values *= -1
        q = input_tensor("q", (71,), "i8")
        array = np.arange(71, dtype=np.int8)
        for executable in self.check(Kernel("inplace", q * 5 + 7), {"q": array}):
            expected = (array * 5 + 7).copy()
            executable(q=array, outputs=(array,))
            np.testing.assert_array_equal(array, expected)

    def test_machine_code(self):
        x = input_tensor("x", (71,))
        q = x.cast("i8", rounding="nearest_even", saturate=True)
        for executable in self.check(Kernel("instructions", q), {"x": np.arange(71, dtype=np.float32)}):
            objdump = Path(self.compiler.identity["compiler"]).with_name("llvm-objdump")
            assembly = subprocess.run([str(objdump), "-d", str(executable.library)], check=True, capture_output=True, text=True).stdout
            for instruction in ("frintn", "fcvtzs", "st1b"):
                self.assertRegex(assembly, r"\b" + instruction + r"\b")
            self.assertNotIn("smstart", assembly)


if __name__ == "__main__": unittest.main()
