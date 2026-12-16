import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower


def exact_equal(actual, expected):
    np.testing.assert_array_equal(actual, expected)
    if expected.dtype.kind == "f":
        finite = np.isfinite(expected)
        word = np.uint32 if expected.dtype.itemsize == 4 else np.uint64
        np.testing.assert_array_equal(actual.view(word)[finite], expected.view(word)[finite])


class ReductionTests(unittest.TestCase):
    def test_reassociation_and_explicit_order(self):
        x = input_tensor("x", (71,))
        ordered = Kernel("sum", x.sum(order="ordered"))
        reassociated = Kernel("sum", x.sum(order="reassociated"))
        self.assertNotEqual(ordered.digest, reassociated.digest)
        self.assertNotIn("order", dict(ordered.outputs[0].attrs))
        self.assertEqual(Kernel.from_json(reassociated.to_json()).digest, reassociated.digest)
        with self.assertRaises(ValueError): x.sum(order="fast")
        target = Target("aarch64-linux-gnu", features=("sve",), sve_bits=512)
        program = lower_sve(reassociated, Schedule(matrix_engine="sve", tile=(1, 64, 1)), target)
        self.assertIn("svaddv_f32", VectorCEmitter().emit(program))
        ir = VectorLLVMEmitter().emit(program)
        self.assertIn("llvm.aarch64.sve.faddv", ir)
        self.assertNotIn("llvm.aarch64.sve.fadda", ir)

    def test_ordered_sum_reference(self):
        x = input_tensor("x", (32,))
        values = np.zeros(32, np.float32)
        values[:3] = [2**24, 1, -(2**24)]
        self.assertEqual(Kernel("ordered", x.sum(order="ordered")).interpret(x=values)[0], 0.)

    def test_extrema_types_empty_and_serialization(self):
        for dtype in ("f32", "f64", "i8", "u8", "i32"):
            x = input_tensor("x", (3, 0), dtype)
            kernel = Kernel("empty", (x.max(1), x.min(1, True)))
            arrays = np.empty((3, 0), dtype=x.dtype.numpy_name)
            results = kernel.interpret(x=arrays)
            low = -np.inf if dtype.startswith("f") else np.iinfo(arrays.dtype).min
            high = np.inf if dtype.startswith("f") else np.iinfo(arrays.dtype).max
            np.testing.assert_array_equal(results[0], low)
            np.testing.assert_array_equal(results[1], high)
            self.assertEqual(Kernel.from_json(kernel.to_json()).digest, kernel.digest)
        with self.assertRaises(TypeError): input_tensor("b", (3,), "bool").max()
        with self.assertRaises(ValueError): input_tensor("x", (3,)).min(2)
        with self.assertRaises(TypeError): input_tensor("x", (3,)).max(keepdims=1)

    def test_signed_zero_and_nan_reference(self):
        x = input_tensor("x", (5, 2))
        array = np.array([[-0., 0.], [0., -0.], [-0., -0.], [np.nan, 1.], [2., np.nan]], np.float32)
        maximum, minimum, absolute = Kernel("extrema", (x.max(1), x.min(1), abs(x))).interpret(x=array)
        exact_equal(maximum, np.array([0., 0., -0., np.nan, np.nan], np.float32))
        exact_equal(minimum, np.array([-0., -0., -0., np.nan, np.nan], np.float32))
        self.assertFalse(np.signbit(absolute[:3]).any())

    def test_codegen_and_legality(self):
        x = input_tensor("x", (3, 67))
        kernel = Kernel("normalize", (x / (x.abs().max(1, True) + .01), x.sum(0)))
        scalar = lower(kernel)
        self.assertIn("aks_maximum_f32", CEmitter().emit(scalar))
        self.assertIn("llvm.maximum.f32", LLVMEmitter().emit(scalar))
        target = Target("aarch64-linux-gnu", features=("sve",), sve_bits=512)
        schedule = Schedule(matrix_engine="sve", tile=(1, 32, 1))
        program = lower_sve(kernel, schedule, target)
        c, ir = VectorCEmitter().emit(program), VectorLLVMEmitter().emit(program)
        self.assertIn("svmaxv_f32", c)
        self.assertIn("llvm.aarch64.sve.fmaxv", ir)
        self.assertNotIn("cblas", c + ir)
        self.assertGreater(program.workspace_bytes, 0)
        with self.assertRaises(NotImplementedError):
            lower_sve(kernel, Schedule(matrix_engine="sve", tile=(1, 32, 1), math_mode="fast"), target)
        with self.assertRaises(NotImplementedError):
            lower_sve(Kernel("double", input_tensor("d", (3,), "f64").sum()), schedule, target)


class NativeReductionMixin:
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get("AKS_TEST_ARTIFACTS")
        cls.compiler = Compiler(cache_dir=str(Path(retained) / ("reduction-" + cls.engine)) if retained else cls.temporary.name)
        cls.target = Target.host()
        cls.rng = np.random.default_rng(930)

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def check(self, kernel, arrays, rows=1, vectors=2):
        schedule = (Schedule(matrix_engine="sve", tile=(rows, vectors * self.target.sve_bits // 32, 1))
                    if self.engine == "sve" else Schedule())
        expected = kernel.interpret(**arrays)
        executables = []
        for backend in ("c", "llvm"):
            executable = self.compiler.build(kernel.bind(arrays), schedule=schedule, backend=backend)
            for actual, reference in zip(executable(**arrays), expected): exact_equal(actual, reference)
            executables.append(executable)
        return executables

    def test_all_axes_tails_and_empty(self):
        for shape in ((0,), (1,), (17,), (71,), (0, 7), (7, 0), (3, 67), (17, 5)):
            x = input_tensor("x", shape)
            outputs = tuple(getattr(x, op)(axis, keepdims, **({'order':'ordered'} if op == 'sum' else {})) for op in ("sum", "max", "min")
                            for axis in range(len(shape)) for keepdims in (False, True))
            self.check(Kernel("axes", outputs), {"x": self.rng.standard_normal(shape).astype(np.float32)})

    def test_fused_broadcast_nested_and_transpose(self):
        x, bias = input_tensor("x", (7, 33)), input_tensor("bias", (33,))
        centered = x - x.sum(1, True, order='ordered') / 33
        variance = (centered * centered).sum(1, True, order='ordered') / 33
        normalized = centered / (variance + .01).sqrt()
        value = ((normalized + bias).T.abs().max(1, True) + 1).sum(0, order='ordered')
        kernel = Kernel("normalization", (normalized, value, x.abs().max(1).sum(order='ordered')))
        arrays = {"x": self.rng.standard_normal((14, 66)).astype(np.float32)[::-2, ::-2],
                  "bias": self.rng.standard_normal(66).astype(np.float32)[::-2]}
        self.check(kernel, arrays, rows=4, vectors=3)

    def test_order_and_special_values(self):
        x = input_tensor("x", (5, 71))
        array = np.zeros((5, 71), np.float32)
        array[0, :3] = [2**24, 1, -(2**24)]
        array[1, 35] = np.nan
        array[2, :] = -0.
        array[3, :2] = [np.inf, -np.inf]
        array[4, :] = -1.
        array[4, 70] = -np.inf
        with np.errstate(invalid="ignore"):
            self.check(Kernel("special", (x.sum(1, order='ordered'), x.max(1), x.min(1), x.sum(0, order='ordered'), x.max(0), x.min(0))), {"x": array})
        small = input_tensor("z", (4, 2))
        zeros = np.array([[-0., 0.], [0., -0.], [-0., -0.], [0., 0.]], np.float32)
        self.check(Kernel("signed_zeros", (small.max(1), small.min(1), small.max(0), small.min(0))), {"z": zeros})

    def test_workspace_reuse_guards_and_alias(self):
        x = input_tensor("x", (5, 33))
        kernel = Kernel("reuse", x / (x.abs().max(1, True) + .01))
        array = self.rng.standard_normal((5, 33)).astype(np.float32)
        for executable in self.check(kernel, {"x": array}):
            backing = np.full(executable.workspace_bytes + 128, 0xA5, np.uint8)
            storage = np.full(array.size + 32, 98765., np.float32)
            output = storage[16:-16].reshape(array.shape)
            for _ in range(2):
                array *= -1.25
                executable(x=array, outputs=(output,), workspace=backing[64:-64])
                exact_equal(output, kernel.interpret(x=array)[0])
                np.testing.assert_array_equal(backing[:64], 0xA5)
                np.testing.assert_array_equal(backing[-64:], 0xA5)
                np.testing.assert_array_equal(storage[:16], 98765.)
                np.testing.assert_array_equal(storage[-16:], 98765.)
            with self.assertRaises(ValueError): executable(x=array, outputs=(array,))


@unittest.skipUnless(os.environ.get("AKS_NATIVE_TESTS") == "1", "requires allocated native compiler")
class ScalarReductionTests(NativeReductionMixin, unittest.TestCase):
    engine = "scalar"

    def test_integer_and_double_extrema(self):
        for dtype in ("i8", "u8", "i32", "f64"):
            x = input_tensor("x", (3, 7), dtype)
            array = np.arange(21, dtype=x.dtype.numpy_name).reshape(3, 7)
            self.check(Kernel("typed", (x.max(1), x.min(0))), {"x": array})


@unittest.skipUnless(os.environ.get("AKS_SME_TESTS") == "1", "requires allocated SVE machine")
class SVEReductionTests(NativeReductionMixin, unittest.TestCase):
    engine = "sve"

    def test_reassociated_tails_and_composition(self):
        for length in (0, 1, 17, 63, 65, 127, 129, 2049):
            x = input_tensor("x", (3, length))
            values = self.rng.standard_normal((3, length)).astype(np.float32)
            kernel = Kernel("mixed_sums", (x.sum(1, order='ordered'), x.sum(1, order="reassociated"),
                                           (x * x).sum(1, order="reassociated")))
            for vectors in (1, 4):
                for backend in ("c", "llvm"):
                    executable = self.compiler.build(kernel, backend=backend,
                        schedule=Schedule(matrix_engine="sve", tile=(1, vectors * self.target.sve_bits // 32, 1)))
                    ordered, reassociated, squared = executable(x=values)
                    exact_equal(ordered, Kernel("ordered", x.sum(1, order='ordered')).interpret(x=values)[0])
                    np.testing.assert_allclose(reassociated, values.astype(np.float64).sum(1), rtol=2e-5, atol=2e-5)
                    np.testing.assert_allclose(squared, (values * values).astype(np.float64).sum(1), rtol=2e-5, atol=2e-5)
        x = input_tensor("x", (5, 71))
        values = np.ones((5, 71), np.float32)
        values[0, 2] = np.nan
        values[1, 3] = np.inf
        values[2, 4] = -np.inf
        values[3, :2] = [np.inf, -np.inf]
        values[4] = -0.
        kernel = Kernel("reassociated_special", x.sum(1, order="reassociated"))
        with np.errstate(invalid="ignore"):
            self.check(kernel, {"x": values})

    def test_machine_code_and_vector_tiles(self):
        x = input_tensor("x", (3, 71))
        kernel = Kernel("instructions", (x.sum(1, order='ordered'), x.max(1), x.min(1)))
        arrays = {"x": self.rng.standard_normal((3, 71)).astype(np.float32)}
        for vectors in (1, 2, 3, 4):
            for executable in self.check(kernel, arrays, rows=2, vectors=vectors):
                objdump = Path(self.compiler.identity["compiler"]).with_name("llvm-objdump")
                assembly = subprocess.run([str(objdump), "-d", str(executable.library)], check=True, capture_output=True, text=True).stdout
                for instruction in ("fadda", "fmaxv", "fminv"):
                    self.assertRegex(assembly, r"\b" + instruction + r"\b")
                self.assertNotIn("smstart", assembly)


if __name__ == "__main__": unittest.main()
