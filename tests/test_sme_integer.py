import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter


INTEGER_TARGET = Target("aarch64-linux-gnu", features=("sve", "sve2", "sme", "sme-i8i32"),
                        sve_bits=512, sme_bits=512)


class IntegerLoweringTests(unittest.TestCase):
    def test_independent_smopa_emitters(self):
        a, b = input_tensor("a", (17, 5), "i8"), input_tensor("b", (5, 19), "i8")
        program = lower_sme(Kernel("int8", a @ b), Schedule(matrix_engine="sme"), INTEGER_TARGET)
        c, ir = ArmCEmitter().emit(program), ArmLLVMEmitter().emit(program)
        self.assertIn("svmopa_za32_s8_m", c)
        self.assertIn("svwhilelt_b8", c)
        self.assertIn("llvm.aarch64.sme.smopa.wide.nxv16i8", ir)
        self.assertIn("llvm.aarch64.sme.read.horiz.nxv4i32", ir)
        self.assertGreater(program.workspace_bytes, 0)
        for text in (c, ir):
            self.assertNotIn("cblas", text)
            self.assertNotIn("mopa_za32_f32", text)

    def test_invalid_k_group_rejected_and_integer_epilogue_fused(self):
        a = input_tensor("a", (16, 16), "i8")
        with self.assertRaises(ValueError):
            lower_sme(Kernel("bad_group", a @ a), Schedule(matrix_engine="sme", tile=(16, 32, 7)), INTEGER_TARGET)
        program = lower_sme(Kernel("epilogue", (a @ a) + 1),
                            Schedule(matrix_engine="sme"), INTEGER_TARGET)
        c, ir = ArmCEmitter().emit(program), ArmLLVMEmitter().emit(program)
        self.assertIn("svadd_s32_x", c)
        self.assertIn("svst1_s32", c)
        self.assertIn("add <vscale x 4 x i32>", ir)
        self.assertIn("llvm.masked.store.nxv4i32", ir)
        self.assertNotIn("svcvt_f32_s32", c)
        self.assertNotIn("sitofp", ir)

    def test_fused_fp32_epilogue_emitters(self):
        a = input_tensor("a", (16, 16), "i8")
        scale = input_tensor("scale", (16,))
        kernel = Kernel("dequantize", ((a @ a).cast("f32") * scale + 1).relu())
        program = lower_sme(kernel, Schedule(matrix_engine="sme"), INTEGER_TARGET)
        c, ir = ArmCEmitter().emit(program), ArmLLVMEmitter().emit(program)
        self.assertIn("svcvt_f32_s32_x", c)
        self.assertIn("sitofp <vscale x 4 x i32>", ir)
        self.assertNotIn("svst1_s32", c)
        self.assertNotIn("llvm.masked.store.nxv4i32", ir)
        with self.assertRaises(NotImplementedError):
            lower_sme(Kernel("integer_first", ((a @ a) + 1).cast("f32")),
                      Schedule(matrix_engine="sme"), INTEGER_TARGET)

    def test_byte_vector_packing_emitters(self):
        a, b = input_tensor("a", (32, 20), "i8"), input_tensor("b", (20, 48), "i8")
        program = lower_sme(Kernel("byte_pack", a @ b), Schedule(matrix_engine="sme"), INTEGER_TARGET)
        c, ir = ArmCEmitter().emit(program), ArmLLVMEmitter().emit(program)
        self.assertIn("vld1q_s8", c)
        self.assertIn("__builtin_memcpy", c)
        self.assertIn("shufflevector <16 x i8>", ir)
        self.assertIn("load i32", ir)


@unittest.skipUnless(os.environ.get("AKS_SME_TESTS") == "1", "requires verified INT8 SME allocation")
class IntegerNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get("AKS_TEST_ARTIFACTS")
        cls.compiler = Compiler(cache_dir=str(Path(retained) / "sme-int8") if retained else cls.temporary.name)
        cls.target = Target.host()
        cls.rng = np.random.default_rng(341)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def check(self, kernel, arrays, columns=2, k_group=32):
        lanes = self.target.sme_bits // 32
        schedule = Schedule(matrix_engine="sme", tile=(lanes, columns * lanes, k_group))
        expected = kernel.interpret(**arrays)[0]
        programs = []
        for backend in ("c", "llvm"):
            executable = self.compiler.build(kernel.bind(arrays), backend=backend, schedule=schedule)
            actual, = executable(**arrays)
            self.assertEqual(actual.dtype, expected.dtype)
            if expected.dtype == np.float32:
                np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-5)
            else:
                np.testing.assert_array_equal(actual, expected)
            programs.append(executable)
        return programs

    def test_shapes_k_residues_and_empty(self):
        for m, n, k in [(1, 1, 1), (7, 3, 2), (15, 17, 3), (16, 32, 4), (17, 19, 5),
                        (33, 65, 35), (17, 19, 0), (0, 19, 3), (17, 0, 3)]:
            a, b = input_tensor("a", (m, k), "i8"), input_tensor("b", (k, n), "i8")
            x, y = self.rng.integers(-128, 128, (m, k), np.int8), self.rng.integers(-128, 128, (k, n), np.int8)
            self.check(Kernel("integer_tails", a @ b), {"a": x, "b": y})

    def test_transpose_negative_strides_and_tiles(self):
        a, b = input_tensor("a", (13, 17), "i8"), input_tensor("b", (67, 13), "i8")
        x = self.rng.integers(-128, 128, (26, 34), np.int8)[::-2, ::2]
        y = self.rng.integers(-128, 128, (134, 26), np.int8)[::2, ::-2]
        for columns in (1, 2, 3, 4):
            self.check(Kernel("integer_views", a.T @ b.T), {"a": x, "b": y}, columns=columns, k_group=12)

    def test_workspace_guards_and_mutation(self):
        a, b = input_tensor("a", (17, 5), "i8"), input_tensor("b", (5, 19), "i8")
        x, y = np.ones((17, 5), np.int8), np.ones((5, 19), np.int8)
        for executable in self.check(Kernel("integer_workspace", a @ b), {"a": x, "b": y}):
            backing = np.full(executable.workspace_bytes + 128, 0xA5, np.uint8)
            workspace = backing[64:-64]
            output_storage = np.full(17 * 19 + 32, 98765, np.int32)
            output = output_storage[16:-16].reshape(17, 19)
            for value in (-128, 127, 0):
                x.fill(value)
                executable(a=x, b=y, outputs=(output,), workspace=workspace)
                np.testing.assert_array_equal(output, 5 * value)
                np.testing.assert_array_equal(backing[:64], 0xA5)
                np.testing.assert_array_equal(backing[-64:], 0xA5)
                np.testing.assert_array_equal(output_storage[:16], 98765)
                np.testing.assert_array_equal(output_storage[-16:], 98765)

    def test_dequantize_composable_epilogue(self):
        for m, n, k in [(17, 67, 13), (3, 5, 0), (0, 5, 3)]:
            a, b = input_tensor("a", (m, k), "i8"), input_tensor("b", (k, n), "i8")
            row_scale = input_tensor("row_scale", (m, 1))
            column_scale = input_tensor("column_scale", (n,))
            bias, scalar = input_tensor("bias", (n, m)), input_tensor("scalar", ())
            result = (a @ b).cast("f32") * row_scale * column_scale + bias.T + scalar
            kernel = Kernel("integer_fusion", (result.relu() + 1).sqrt())
            arrays = {"a": self.rng.integers(-128, 128, (m, k), np.int8),
                      "b": self.rng.integers(-128, 128, (k, n), np.int8),
                      "row_scale": np.full((m, 1), .03125, np.float32),
                      "column_scale": np.linspace(.1, 1., n * 2, dtype=np.float32)[::-2],
                      "bias": self.rng.normal(size=(n, m)).astype(np.float32),
                      "scalar": np.array(.5, np.float32)}
            for executable in self.check(kernel, arrays, columns=4):
                backing = np.full(executable.workspace_bytes + 128, 0xA5, np.uint8)
                for value in (-3., 4.):
                    arrays["scalar"][...] = value
                    arrays["column_scale"] *= .5
                    actual, = executable(**arrays, workspace=backing[64:-64])
                    np.testing.assert_allclose(actual, kernel.interpret(**arrays)[0], rtol=2e-6, atol=2e-5)
                    np.testing.assert_array_equal(backing[:64], 0xA5)
                    np.testing.assert_array_equal(backing[-64:], 0xA5)

    def test_dequantize_wrap_then_convert(self):
        a, b = input_tensor("a", (1, 140000), "i8"), input_tensor("b", (140000, 1), "i8")
        self.check(Kernel("wrap_convert", (a @ b).cast("f32") * .5),
                   {"a": np.full((1, 140000), 127, np.int8), "b": np.full((140000, 1), 127, np.int8)})

    def test_byte_pack_layout_dispatch_and_guards(self):
        a, b = input_tensor("a", (32, 20), "i8"), input_tensor("b", (20, 48), "i8")
        kernel = Kernel("byte_pack_layouts", a @ b)
        x = self.rng.integers(-128, 128, 32 * 20 + 1, np.int8)[1:].reshape(32, 20)
        y = self.rng.integers(-128, 128, 20 * 48 + 1, np.int8)[1:].reshape(20, 48)
        for executable in self.check(kernel, {"a": x, "b": y}, columns=3):
            backing = np.full(executable.workspace_bytes + 128, 0xA5, np.uint8)
            for left in (x, np.asfortranarray(x), x[::-1, ::-1], np.repeat(x, 2, axis=1)[:, ::2]):
                for right in (y, np.asfortranarray(y), y[::-1, ::-1], np.repeat(y, 2, axis=1)[:, ::2]):
                    actual, = executable(a=left, b=right, workspace=backing[64:-64])
                    np.testing.assert_array_equal(actual, left.astype(np.int32) @ right.astype(np.int32))
                    np.testing.assert_array_equal(backing[:64], 0xA5)
                    np.testing.assert_array_equal(backing[-64:], 0xA5)

    def test_int32_wraparound(self):
        a, b = input_tensor("a", (1, 140000), "i8"), input_tensor("b", (140000, 1), "i8")
        x, y = np.full((1, 140000), 127, np.int8), np.full((140000, 1), 127, np.int8)
        exact = (x.astype(np.int64) @ y.astype(np.int64)).astype(np.int32)
        for executable in self.check(Kernel("integer_wrap", a @ b), {"a": x, "b": y}):
            np.testing.assert_array_equal(executable(a=x, b=y)[0], exact)

    def test_machine_code_smopa(self):
        a, b = input_tensor("a", (16, 4), "i8"), input_tensor("b", (4, 32), "i8")
        arrays = {"a": np.ones((16, 4), np.int8), "b": np.ones((4, 32), np.int8)}
        for executable in self.check(Kernel("integer_assembly", a @ b), arrays):
            objdump = Path(self.compiler.identity["compiler"]).with_name("llvm-objdump")
            result = subprocess.run([str(objdump), "-d", str(executable.library)], check=True, text=True, capture_output=True)
            self.assertIn("smopa", result.stdout)
            self.assertIn("smstart", result.stdout)
            (executable.library.parent / "assembly.txt").write_text(result.stdout)
