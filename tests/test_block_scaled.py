import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, block_scaled_matmul, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower


def scalar_reference(a, b, sa, sb, block):
    bm, bn, bk = block
    result = np.zeros((a.shape[0], b.shape[1]), np.float32)
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            total = np.float32(0)
            for start in range(0, a.shape[1], bk):
                exact = sum(int(a[i, k]) * int(b[k, j]) for k in range(start, min(start + bk, a.shape[1])))
                wrapped = (exact + 2**31) % 2**32 - 2**31
                part = np.float32(np.float32(wrapped) * sa[i // bm, start // bk])
                part = np.float32(part * sb[start // bk, j // bn])
                total = np.float32(total + part)
            result[i, j] = total
    return result


def case(m, n, k, block):
    bm, bn, bk = block
    gm, gn, gk = (m + bm - 1) // bm, (n + bn - 1) // bn, (k + bk - 1) // bk
    a, b = input_tensor("a", (m, k), "i8"), input_tensor("b", (k, n), "i8")
    sa, sb = input_tensor("sa", (gm, gk)), input_tensor("sb", (gk, gn))
    kernel = Kernel("block_scaled", block_scaled_matmul(a, b, sa, sb, block=block))
    rng = np.random.default_rng(828)
    arrays = {"a": rng.integers(-128, 128, (m, k), np.int8),
              "b": rng.integers(-128, 128, (k, n), np.int8),
              "sa": rng.integers(-4, 5, (gm, gk)).astype(np.float32) * .125,
              "sb": rng.integers(-4, 5, (gk, gn)).astype(np.float32) * .25}
    return kernel, arrays


class BlockScaleTests(unittest.TestCase):
    def test_distinct_scales_not_final_scale(self):
        kernel, arrays = case(1, 1, 6, (1, 1, 3))
        arrays.update(a=np.ones((1, 6), np.int8), b=np.ones((6, 1), np.int8),
                      sa=np.array([[1, 4]], np.float32), sb=np.array([[2], [3]], np.float32))
        np.testing.assert_array_equal(kernel.interpret(**arrays)[0], [[42.]])

    def test_reference_shapes_tails_and_empty(self):
        for m, n, k in ((5, 19, 17), (0, 5, 3), (3, 0, 5), (3, 7, 0)):
            for block in ((1, 1, 1), (3, 5, 3), (8, 32, 4), (16, 16, 32)):
                kernel, arrays = case(m, n, k, block)
                expected = scalar_reference(arrays["a"], arrays["b"], arrays["sa"], arrays["sb"], block)
                np.testing.assert_array_equal(kernel.interpret(**arrays)[0], expected)

    def test_roundtrip_and_invalid_contracts(self):
        kernel, _ = case(5, 19, 17, (3, 5, 3))
        self.assertEqual(Kernel.from_json(kernel.to_json()).digest, kernel.digest)
        a, b, sa, sb = kernel.outputs[0].args
        for block in ((0, 5, 3), (True, 5, 3), (3, 5), (-1, 5, 3)):
            with self.assertRaises(ValueError): block_scaled_matmul(a, b, sa, sb, block=block)
        with self.assertRaises(TypeError): block_scaled_matmul(a.cast("f32"), b.cast("f32"), sa, sb, block=(3, 5, 3))
        with self.assertRaises(TypeError): block_scaled_matmul(a, b, sa.cast("f64"), sb, block=(3, 5, 3))
        with self.assertRaises(ValueError): block_scaled_matmul(a, b, input_tensor("bad", (1, 1)), sb, block=(3, 5, 3))
        malformed = json.loads(kernel.to_json())
        malformed["nodes"][-1]["attrs"]["block"] = [3, 5, 4]
        with self.assertRaises(ValueError): Kernel.from_json(json.dumps(malformed))

    def test_symbolic_scale_constraints(self):
        a, b = input_tensor("a", ("M", "K"), "i8"), input_tensor("b", ("K", "N"), "i8")
        sa, sb = input_tensor("sa", ("GM", "GK")), input_tensor("sb", ("GK", "GN"))
        kernel = Kernel("symbolic_blocks", block_scaled_matmul(a, b, sa, sb, block=(3, 5, 3)))
        _, arrays = case(5, 19, 17, (3, 5, 3))
        self.assertEqual(kernel.bind(arrays).outputs[0].shape, (5, 19))
        arrays["sa"] = np.ones((3, 6), np.float32)
        with self.assertRaises(ValueError): kernel.bind(arrays)

    def test_independent_lowerings(self):
        kernel, _ = case(17, 19, 13, (5, 7, 3))
        program = lower(kernel)
        self.assertIn("int32_t", CEmitter().emit(program))
        self.assertIn("sitofp i32", LLVMEmitter().emit(program))
        target = Target("aarch64-linux-gnu", features=("sve", "sve2", "sme", "sme-i8i32"),
                        sve_bits=512, sme_bits=512)
        program = lower_sme(kernel, Schedule(matrix_engine="sme"), target)
        c, ir = ArmCEmitter().emit(program), ArmLLVMEmitter().emit(program)
        self.assertIn("svmopa_za32_s8_m", c)
        self.assertIn("llvm.aarch64.sme.smopa", ir)
        self.assertNotIn("svst1_s32", c)
        self.assertNotIn("llvm.masked.store.nxv4i32", ir)
        self.assertNotIn("cblas", c + ir)

    def test_pairing_contract_and_codegen(self):
        target = Target("aarch64-linux-gnu", features=("sve", "sve2", "sme", "sme-i8i32", "sme-f32f32"),
                        sve_bits=512, sme_bits=512)
        kernel, _ = case(17, 19, 13, (5, 7, 3))
        ordinary = Schedule(matrix_engine="sme")
        paired = Schedule(matrix_engine="sme", pair_scale_groups=True)
        self.assertNotEqual(ordinary.to_dict(), paired.to_dict())
        plain_program = lower_sme(kernel, ordinary, target)
        paired_program = lower_sme(kernel, paired, target)
        self.assertEqual(plain_program.workspace_bytes, paired_program.workspace_bytes)
        for emitter in (ArmCEmitter(), ArmLLVMEmitter()):
            source = emitter.emit(paired_program)
            self.assertNotIn("cblas", source)
        for options in ({"pair_scale_groups": 1}, {"pair_scale_groups": True},
                        {"matrix_engine": "sve", "pair_scale_groups": True}):
            with self.assertRaises(ValueError): Schedule(**options)
        with self.assertRaises(ValueError):
            lower_sme(kernel, Schedule(matrix_engine="sme", tile=(16, 48, 32), pair_scale_groups=True), target)
        for dtype in ("i8", "f32"):
            a, b = input_tensor("a", (16, 16), dtype), input_tensor("b", (16, 16), dtype)
            with self.assertRaises(ValueError): lower_sme(Kernel("raw", a @ b), paired, target)


class NativeBlockMixin:
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get("AKS_TEST_ARTIFACTS")
        cls.compiler = Compiler(cache_dir=str(Path(retained) / ("block-" + cls.engine)) if retained else cls.temporary.name)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def check(self, kernel, arrays, columns=2):
        schedule = (Schedule(matrix_engine="sme", tile=(self.target.sme_bits // 32,
                    columns * self.target.sme_bits // 32, 12),
                    pair_scale_groups=getattr(self, "paired", False)) if self.engine == "sme" else Schedule())
        expected = kernel.interpret(**arrays)[0]
        executables = []
        for backend in ("c", "llvm"):
            executable = self.compiler.build(kernel.bind(arrays), backend=backend, schedule=schedule)
            actual, = executable(**arrays)
            np.testing.assert_array_equal(actual, expected)
            finite = np.isfinite(expected)
            np.testing.assert_array_equal(actual.view(np.uint32)[finite], expected.view(np.uint32)[finite])
            executables.append(executable)
        return executables

    def test_k_groups_and_tails(self):
        for bk in (1, 2, 3, 4, 7, 32):
            kernel, arrays = case(5, 19, 17, (3, 5, bk))
            self.check(kernel, arrays)

    def test_empty_dimensions(self):
        for shape in ((0, 5, 3), (3, 0, 5), (3, 7, 0)):
            self.check(*case(*shape, (3, 5, 3)))

    def test_partial_wrap_before_scaling(self):
        kernel, arrays = case(1, 1, 140001, (1, 1, 140000))
        arrays["a"].fill(127)
        arrays["b"].fill(127)
        arrays["sa"][...] = [.5, 2.]
        arrays["sb"].fill(1.)
        expected = scalar_reference(arrays["a"], arrays["b"], arrays["sa"], arrays["sb"], (1, 1, 140000))
        np.testing.assert_array_equal(kernel.interpret(**arrays)[0], expected)
        self.check(kernel, arrays)

    def test_strided_scales_epilogue_and_reuse(self):
        _, arrays = case(17, 35, 20, (5, 7, 7))
        a, b = input_tensor("a", (20, 17), "i8"), input_tensor("b", (35, 20), "i8")
        sa, sb = input_tensor("sa", (3, 4)), input_tensor("sb", (5, 3))
        value = block_scaled_matmul(a.T, b.T, sa.T, sb.T, block=(5, 7, 7))
        bias = input_tensor("bias", (35,))
        kernel = Kernel("block_views", (value + bias).relu())
        arrays = {key: array.T[::-1, ::-1] for key, array in arrays.items()}
        arrays["bias"] = np.arange(35, dtype=np.float32)
        for executable in self.check(kernel, arrays, columns=2 if getattr(self, "paired", False) else 3):
            backing = np.full(executable.workspace_bytes + 128, 0xA5, np.uint8)
            storage = np.full(17 * 35 + 32, 98765., np.float32)
            output = storage[16:-16].reshape(17, 35)
            for _ in range(2):
                arrays["sa"] *= -2.
                executable(**arrays, outputs=(output,), workspace=backing[64:-64])
                np.testing.assert_array_equal(output, kernel.interpret(**arrays)[0])
                np.testing.assert_array_equal(backing[:64], 0xA5)
                np.testing.assert_array_equal(backing[-64:], 0xA5)
                np.testing.assert_array_equal(storage[:16], 98765.)
                np.testing.assert_array_equal(storage[-16:], 98765.)

    def test_nonfinite_scales(self):
        kernel, arrays = case(3, 5, 9, (1, 1, 3))
        arrays["sa"][0, 0] = np.nan
        arrays["sa"][1, 1] = np.inf
        arrays["sb"][2, 2] = -np.inf
        with np.errstate(invalid="ignore"):
            self.check(kernel, arrays)


@unittest.skipUnless(os.environ.get("AKS_NATIVE_TESTS") == "1", "requires allocated native compiler")
class ScalarBlockTests(NativeBlockMixin, unittest.TestCase):
    engine = "scalar"


@unittest.skipUnless(os.environ.get("AKS_SME_TESTS") == "1", "requires verified SME allocation")
class SMEBlockTests(NativeBlockMixin, unittest.TestCase):
    engine = "sme"


@unittest.skipUnless(os.environ.get("AKS_SME_TESTS") == "1", "requires verified SME allocation")
class SMEPairedBlockTests(NativeBlockMixin, unittest.TestCase):
    engine = "sme"
    paired = True

    def test_order_and_non_power_of_two_scales(self):
        kernel, arrays = case(1, 1, 3, (1, 1, 1))
        arrays["a"].fill(1)
        arrays["b"].fill(1)
        arrays["sa"][...] = [2**24, 1, -(2**24)]
        arrays["sb"].fill(1)
        self.assertEqual(kernel.interpret(**arrays)[0][0, 0], 0.)
        self.check(kernel, arrays, columns=1)
        rng = np.random.default_rng(924)
        for groups in (1, 2, 3, 4, 5):
            kernel, arrays = case(17, 35, 3 * groups, (5, 7, 3))
            for name in ("sa", "sb"):
                arrays[name] = rng.standard_normal(arrays[name].shape).astype(np.float32)
            for columns in (1, 2): self.check(kernel, arrays, columns=columns)


if __name__ == "__main__": unittest.main()
