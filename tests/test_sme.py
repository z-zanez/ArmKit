import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, select
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter


LX2 = Target("aarch64-linux-gnu", features=("sve", "sve2", "sme", "sme-f32f32"), sve_bits=512, sme_bits=512)


class SMELoweringTests(unittest.TestCase):
    def kernel(self):
        a = input_tensor("a", (17, 13))
        b = input_tensor("b", (13, 19))
        bias = input_tensor("bias", (19,))
        return Kernel("sme", (a @ b + bias).relu())

    def test_two_independent_emitters(self):
        program = lower_sme(self.kernel(), Schedule(matrix_engine="sme"), LX2)
        c, ir = ArmCEmitter().emit(program), ArmLLVMEmitter().emit(program)
        self.assertIn("svmopa_za32_f32_m(1", c)
        self.assertIn("llvm.aarch64.sme.mopa.nxv4f32", ir)
        self.assertIn('"aarch64_new_za"', ir)
        self.assertIn("svwhilelt_b32", c)
        for text in (c, ir):
            self.assertNotIn("cblas", text)

    def test_packing_does_not_require_fa64(self):
        target = Target("aarch64-linux-gnu", features=("sve", "sve2", "sme", "sme-f32f32"), sme_bits=512)
        program = lower_sme(self.kernel(), Schedule(matrix_engine="sme"), target)
        self.assertGreater(program.workspace_bytes, 0)
        self.assertTrue(program.setup)
        self.assertNotIn("gather", ArmCEmitter().emit(program))
        self.assertNotIn("gather", ArmLLVMEmitter().emit(program))

    def test_tile_validation(self):
        for tile in [(8, 32, 32), (16, 17, 32), (16, 80, 32)]:
            with self.assertRaises(ValueError): lower_sme(self.kernel(), Schedule(matrix_engine="sme", tile=tile), LX2)

    def test_packing_uses_blocked_vectors(self):
        program = lower_sme(self.kernel(), Schedule(matrix_engine="sme"), LX2)
        def operations(block):
            for instruction in block:
                yield instruction.op
                yield from operations(instruction.body)
        self.assertIn("pack_store4", list(operations(program.setup)))
        self.assertIn("shuffle4", list(operations(program.setup)))

    def test_int8_requires_datatype_capability(self):
        a, b = input_tensor("a", (16, 16), "i8"), input_tensor("b", (16, 16), "i8")
        with self.assertRaises(ValueError):
            lower_sme(Kernel("int8", a @ b), Schedule(matrix_engine="sme"), LX2)


@unittest.skipUnless(os.environ.get("AKS_SME_TESTS") == "1", "requires verified SME compute allocation")
class SMENativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get("AKS_TEST_ARTIFACTS")
        cls.compiler = Compiler(cache_dir=str(Path(retained) / "sme") if retained else cls.temporary.name)
        cls.target = Target.host()
        cls.target.require("sme")
        cls.rng = np.random.default_rng(714)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def check(self, kernel, inputs, *, tile=None):
        lanes = self.target.sme_bits // 32
        schedule = Schedule(matrix_engine="sme", tile=tile or (lanes, lanes * 2, 32))
        expected = kernel.interpret(**inputs)[0]
        executables = []
        for backend in ("c", "llvm"):
            with self.subTest(backend=backend, shape=expected.shape, tile=schedule.tile):
                executable = self.compiler.build(kernel.bind(inputs), backend=backend, schedule=schedule)
                actual = executable(**inputs)[0]
                np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=3e-5, equal_nan=True)
                executables.append(executable)
        return executables

    def test_shapes_tail_and_empty(self):
        for m, n, k in [(1, 1, 1), (7, 3, 5), (17, 19, 13), (16, 32, 32),
                        (31, 65, 33), (37, 17, 0), (0, 19, 3), (17, 0, 3)]:
            a, b = input_tensor("a", (m, k)), input_tensor("b", (k, n))
            x = self.rng.normal(size=(m, k)).astype(np.float32)
            y = self.rng.normal(size=(k, n)).astype(np.float32)
            self.check(Kernel("tails", a @ b), {"a": x, "b": y})

    def test_fused_broadcast_arithmetic(self):
        a, b = input_tensor("a", (17, 13)), input_tensor("b", (13, 19))
        bias, scale = input_tensor("bias", (19,)), input_tensor("scale", (17, 1))
        result = ((a @ b + bias) * scale - 1).relu()
        kernel = Kernel("fused", (result + 1).sqrt() / 2)
        self.check(kernel, {"a": self.rng.normal(size=(17, 13)).astype(np.float32),
                            "b": self.rng.normal(size=(13, 19)).astype(np.float32),
                            "bias": self.rng.normal(size=19).astype(np.float32),
                            "scale": self.rng.normal(size=(17, 1)).astype(np.float32)})

    def test_views_negative_strides(self):
        a, b = input_tensor("a", (13, 17)), input_tensor("b", (19, 13))
        bias = input_tensor("bias", ())
        x = self.rng.normal(size=(13, 34)).astype(np.float32)[:, ::-2]
        y = self.rng.normal(size=(38, 13)).astype(np.float32)[::-2]
        self.check(Kernel("views", a.T @ b.T + bias), {"a": x, "b": y, "bias": np.array(.25, np.float32)})

    def test_all_za_tiles(self):
        a, b = input_tensor("a", (33, 37)), input_tensor("b", (37, 67))
        x, y = self.rng.normal(size=(33, 37)).astype(np.float32), self.rng.normal(size=(37, 67)).astype(np.float32)
        lanes = self.target.sme_bits // 32
        for columns in (1, 2, 3, 4):
            self.check(Kernel("tiles", a @ b), {"a": x, "b": y}, tile=(lanes, columns * lanes, 7))

    def test_packing_layouts_and_edges(self):
        for m, n, k in [(15, 17, 16), (32, 31, 33), (65, 33, 17)]:
            a, b = input_tensor("a", (m, k)), input_tensor("b", (k, n))
            bias = input_tensor("bias", (m, n))
            arrays = {"a": np.asfortranarray(self.rng.normal(size=(m, k)).astype(np.float32)),
                      "b": self.rng.normal(size=(k, 2 * n)).astype(np.float32)[:, ::-2],
                      "bias": np.asfortranarray(self.rng.normal(size=(m, n)).astype(np.float32))}
            self.check(Kernel("pack_layouts", a @ b + bias), arrays)

    def test_machine_code_contains_fmopa(self):
        a, b = input_tensor("a", (16, 8)), input_tensor("b", (8, 32))
        programs = self.check(Kernel("assembly", a @ b), {"a": np.ones((16, 8), np.float32), "b": np.ones((8, 32), np.float32)})
        objdump = Path(self.compiler.identity["compiler"]).with_name("llvm-objdump")
        for executable in programs:
            result = subprocess.run([str(objdump), "-d", str(executable.library)], check=True, text=True, capture_output=True)
            self.assertIn("fmopa", result.stdout)
            self.assertIn("smstart", result.stdout)
            self.assertIn("smstop", result.stdout)
            (executable.library.parent / "assembly.txt").write_text(result.stdout)

    def test_workspace_reuse_guards_and_invalidation(self):
        a, b = input_tensor("a", (17, 13)), input_tensor("b", (13, 19))
        kernel = Kernel("workspace", a @ b)
        x, y = np.ones((17, 13), np.float32), np.ones((13, 19), np.float32)
        for executable in self.check(kernel, {"a": x, "b": y}):
            size = executable.workspace_bytes // 4
            storage = np.full(size + 32, 12345., np.float32)
            workspace = storage[16:-16]
            output_storage = np.full(17 * 19 + 32, 54321., np.float32)
            output = output_storage[16:-16].reshape(17, 19)
            for value in (1., 2., -3.):
                x.fill(value)
                executable(a=x, b=y, outputs=(output,), workspace=workspace)
                np.testing.assert_allclose(output, 13 * value)
                np.testing.assert_array_equal(storage[:16], 12345.)
                np.testing.assert_array_equal(storage[-16:], 12345.)
                np.testing.assert_array_equal(output_storage[:16], 54321.)
                np.testing.assert_array_equal(output_storage[-16:], 54321.)
            with self.assertRaises(ValueError): executable(a=x, b=y, workspace=workspace[:-1])
            overlapping = np.empty(max(size, 17 * 19), np.float32)
            with self.assertRaises(ValueError):
                executable(a=x, b=y, outputs=(overlapping[:17 * 19].reshape(17, 19),), workspace=overlapping)

    def test_reject_changed_vector_length(self):
        from unittest.mock import patch
        a, b = input_tensor("a", (16, 8)), input_tensor("b", (8, 32))
        arrays = {"a": np.ones((16, 8), np.float32), "b": np.ones((8, 32), np.float32)}
        programs = self.check(Kernel("length", a @ b), arrays)
        target = Target("aarch64-linux-gnu", features=("sme", "sve", "sve2", "sme-f32f32"), sme_bits=256)
        for executable in programs:
            with patch("aks.runtime.Target.host", return_value=target):
                with self.assertRaises(ValueError): executable(**arrays)

    def test_layout_dispatch_on_each_call(self):
        a, b = input_tensor("a", (17, 13)), input_tensor("b", (13, 19))
        kernel = Kernel("layout_dispatch", a @ b)
        x = self.rng.normal(size=(17, 13)).astype(np.float32)
        y = self.rng.normal(size=(13, 19)).astype(np.float32)
        for executable in self.check(kernel, {"a": x, "b": y}):
            scratch = np.full(executable.workspace_bytes // 4, np.nan, np.float32)
            for lhs, rhs in [(np.asfortranarray(x), y), (x, np.asfortranarray(y)),
                             (x[::-1, ::-1], y[::-1, ::-1]), (x, y)]:
                output, = executable(a=lhs, b=rhs, workspace=scratch)
                np.testing.assert_allclose(output, lhs @ rhs, atol=3e-5, rtol=3e-5)

    def test_nested_za_state_and_c_abi(self):
        a, b = input_tensor("a", (16, 8)), input_tensor("b", (8, 32))
        programs = self.check(Kernel("nested_za", a @ b),
                              {"a": np.ones((16, 8), np.float32), "b": np.ones((8, 32), np.float32)})
        caller = r'''
#include <arm_sme.h>
#include <arm_sve.h>
#include <stdint.h>
#include <stdlib.h>
extern int aks_kernel(void **, void **, const int64_t *, void *);
extern uint64_t aks_workspace_size(void);
__arm_locally_streaming __arm_new("za")
static int invoke(void **inputs, void **outputs, const int64_t *strides, void *workspace) {
    svbool_t p = svptrue_b32();
    svzero_za();
    svmopa_za32_f32_m(0, p, p, svdup_n_f32(2), svdup_n_f32(3));
    int result = aks_kernel(inputs, outputs, strides, workspace);
    svfloat32_t preserved = svread_hor_za32_f32_m(svdup_n_f32(0), p, 0, 0);
    return result || svptest_any(p, svcmpne_n_f32(p, preserved, 6));
}
int main(void) {
    float a[128], b[256], c[512];
    for (int i=0; i<128; ++i) a[i]=1;
    for (int i=0; i<256; ++i) b[i]=1;
    void *inputs[]={a,b}, *outputs[]={c}; int64_t strides[]={8,1,32,1};
    void *workspace=malloc(aks_workspace_size());
    if(!workspace) return 3;
    int result=invoke(inputs,outputs,strides,workspace);
    for(int i=0;i<512;++i) if(c[i] != 8) result=2;
    free(workspace); return result;
}
'''
        for executable in programs:
            folder = executable.library.parent
            source, binary = folder / "nested-caller.c", folder / "nested-caller"
            source.write_text(caller)
            command = [self.compiler.identity["compiler"], *self.compiler.toolchain.flags,
                       "-O2", "-march=armv9-a+sme", "-rtlib=compiler-rt", "-Werror=undefined-arm-streaming",
                       str(source), str(executable.library), "-Wl,-rpath," + str(folder), "-o", str(binary)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            subprocess.run([str(binary)], check=True, capture_output=True, text=True)


if __name__ == "__main__": unittest.main()
