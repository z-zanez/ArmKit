import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter


class SVELoweringTests(unittest.TestCase):
    def test_vector_only_target(self):
        a, b = input_tensor("a", (17, 13)), input_tensor("b", (13, 19))
        target = Target("aarch64-linux-gnu", features=("sve",), sve_bits=512)
        program = lower_sve(Kernel("sve", (a @ b + 1).relu()),
                            Schedule(matrix_engine="sve", tile=(1, 32, 1)), target)
        c = VectorCEmitter().emit(program)
        ir = VectorLLVMEmitter().emit(program)
        self.assertIn("svmla_f32_m", c)
        self.assertIn("phi <vscale x 4 x float>", ir)
        self.assertIn("llvm.aarch64.sve.fmla", ir)
        for text in (c, ir):
            self.assertNotIn("mopa", text)
            self.assertNotIn("streaming", text)
            self.assertNotIn("cblas", text)

    def test_invalid_vector_schedule(self):
        a = input_tensor("a", (16, 16))
        target = Target("aarch64-linux-gnu", features=("sve",), sve_bits=512)
        with self.assertRaises(ValueError):
            lower_sve(Kernel("bad", a @ a), Schedule(matrix_engine="sve"), target)

    def test_standalone_vectors(self):
        a = input_tensor("a", (71,))
        target = Target("aarch64-linux-gnu", features=("sve",), sve_bits=512)
        schedule = Schedule(matrix_engine="sve", tile=(1, 64, 1))
        program = lower_sve(Kernel("scal", a * 2), schedule, target)
        self.assertIn("llvm.aarch64.sve.fmul", VectorLLVMEmitter().emit(program))
        program = lower_sve(Kernel("bool_output", a > 0), schedule, target)
        self.assertIn("llvm.masked.store.nxv4i8", VectorLLVMEmitter().emit(program))

    def test_fp32_multiple_outputs_use_general_vector_lowering(self):
        x = input_tensor('x', (3, 17))
        kernel = Kernel('multi_output', (x * 2, x + 3))
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
        program = lower_sve(kernel, schedule, target)
        for emitter in (VectorCEmitter(), VectorLLVMEmitter()):
            self.assertTrue(emitter.emit(program))
        with self.assertRaises(NotImplementedError):
            lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 32, 1), vector_loop='split'), target)


@unittest.skipUnless(os.environ.get("AKS_SME_TESTS") == "1", "requires allocated SVE machine")
class SVENativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get("AKS_TEST_ARTIFACTS")
        cls.compiler = Compiler(cache_dir=str(Path(retained) / "sve") if retained else cls.temporary.name)
        cls.target = Target.host()
        cls.rng = np.random.default_rng(977)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def check(self, kernel, arrays, vectors=2, rows=4):
        lanes = self.target.sve_bits // 32
        outputs = []
        for backend in ("c", "llvm"):
            executable = self.compiler.build(kernel.bind(arrays), backend=backend,
                schedule=Schedule(matrix_engine="sve", tile=(rows, lanes * vectors, 1)))
            reference = kernel.interpret(**arrays)[0]
            np.testing.assert_allclose(executable(**arrays)[0], reference, atol=3e-5, rtol=3e-5)
            outputs.append(executable)
        return outputs

    def test_shapes_and_tails(self):
        for m, n, k in [(1, 1, 1), (7, 3, 5), (17, 19, 13), (3, 67, 17),
                        (7, 17, 0), (0, 19, 3), (17, 0, 3)]:
            a, b = input_tensor("a", (m, k)), input_tensor("b", (k, n))
            arrays = {"a": self.rng.normal(size=(m, k)).astype(np.float32),
                      "b": self.rng.normal(size=(k, n)).astype(np.float32)}
            self.check(Kernel("vector_tails", a @ b), arrays)

    def test_fusion_strides_and_accumulators(self):
        a, b = input_tensor("a", (13, 17)), input_tensor("b", (67, 13))
        bias, scale = input_tensor("bias", (67,)), input_tensor("scale", (17, 1))
        kernel = Kernel("vector_fusion", ((a.T @ b.T + bias).relu() + 1).sqrt() * scale)
        arrays = {"a": self.rng.normal(size=(13, 34)).astype(np.float32)[:, ::-2],
                  "b": self.rng.normal(size=(134, 13)).astype(np.float32)[::-2],
                  "bias": self.rng.normal(size=67).astype(np.float32),
                  "scale": self.rng.normal(size=(17, 1)).astype(np.float32)}
        for vectors in (1, 2, 3, 4):
            self.check(kernel, arrays, vectors)

    def test_row_tiles(self):
        a, b = input_tensor("a", (9, 7)), input_tensor("b", (7, 17))
        arrays = {"a": self.rng.normal(size=(9, 7)).astype(np.float32),
                  "b": self.rng.normal(size=(7, 17)).astype(np.float32)}
        for rows in (1, 2, 4, 8):
            self.check(Kernel("vector_rows", a @ b), arrays, rows=rows)
        self.check(Kernel("vector_rows", a @ b), arrays, rows=16, vectors=1)

    def test_sixteen_row_fusion_and_tails(self):
        a, b = input_tensor('a', (17, 7)), input_tensor('b', (7, 19))
        arrays = {'a': self.rng.normal(size=(17, 14)).astype(np.float32)[:, ::-2],
                  'b': self.rng.normal(size=(14, 19)).astype(np.float32)[::2]}
        self.check(Kernel('sixteen_rows', (a @ b + 1).relu()), arrays, rows=16, vectors=1)

    def test_elementwise_fusion_and_layouts(self):
        for shape in [(), (0,), (1,), (15,), (65,), (3, 17), (0, 7)]:
            a, b = input_tensor("a", shape), input_tensor("b", shape)
            x = self.rng.normal(size=shape).astype(np.float32)
            y = self.rng.normal(size=shape).astype(np.float32)
            self.check(Kernel("copy", a), {"a": x}, rows=1)
            self.check(Kernel("axpy", a * 2 + b), {"a": x, "b": y}, rows=1)
        a, bias = input_tensor("a", (17, 3)), input_tensor("bias", (17,))
        arrays = {"a": self.rng.normal(size=(34, 3)).astype(np.float32)[::-2],
                  "bias": self.rng.normal(size=34).astype(np.float32)[::-2]}
        self.check(Kernel("vector_layout", ((a.T + bias).relu() + 1).sqrt()), arrays, rows=2)

    def test_pointwise_inplace(self):
        a, b = input_tensor("a", (71,)), input_tensor("b", (71,))
        x, y = np.arange(71, dtype=np.float32), np.ones(71, np.float32)
        for executable in self.check(Kernel("inplace_axpy", a * 2 + b), {"a": x, "b": y}, rows=1):
            output = y.copy()
            expected = 2 * x + output
            executable(a=x, b=output, outputs=(output,))
            np.testing.assert_array_equal(output, expected)
            storage = np.zeros(72, np.float32)
            with self.assertRaises(ValueError):
                executable(a=x, b=storage[:-1], outputs=(storage[1:],))

    def test_scalar_hoist_refreshes_each_call(self):
        a, alpha = input_tensor("a", (71,)), input_tensor("alpha", ())
        x, scale = np.arange(71, dtype=np.float32), np.array(2, np.float32)
        for executable in self.check(Kernel("scale_refresh", a * alpha), {"a": x, "alpha": scale}, rows=1):
            for value in (-1, 3, .25):
                scale[...] = value
                np.testing.assert_array_equal(executable(a=x, alpha=scale)[0], x * value)

    def test_machine_code_and_vector_length_guard(self):
        from unittest.mock import patch
        a, b = input_tensor("a", (3, 13)), input_tensor("b", (13, 19))
        arrays = {"a": np.ones((3, 13), np.float32), "b": np.ones((13, 19), np.float32)}
        for executable in self.check(Kernel("vector_assembly", a @ b), arrays):
            objdump = Path(self.compiler.identity["compiler"]).with_name("llvm-objdump")
            result = subprocess.run([str(objdump), "-d", str(executable.library)],
                                    check=True, text=True, capture_output=True)
            self.assertIn("fmla", result.stdout)
            self.assertNotIn("smstart", result.stdout)
            (executable.library.parent / "assembly.txt").write_text(result.stdout)
            changed = Target("aarch64-linux-gnu", features=("sve",), sve_bits=256)
            with patch("aks.runtime.Target.host", return_value=changed):
                with self.assertRaises(ValueError): executable(**arrays)


if __name__ == "__main__": unittest.main()
