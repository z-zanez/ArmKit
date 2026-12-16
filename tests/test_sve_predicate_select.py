import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, select
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter


def expression(dtype):
    x = input_tensor("x", (3, 71), dtype)
    condition = select(x > 0, x < 37, x > -11 if dtype != "u8" else x < 17)
    return Kernel("predicate_select", select(condition, x, x * 3))


class PredicateSelectTests(unittest.TestCase):
    def test_both_emitters_use_predicate_values(self):
        target = Target("aarch64-linux-gnu", features=("sve",), sve_bits=512)
        for dtype in ("f32", "i8", "u8", "i32"):
            program = lower_sve(expression(dtype), Schedule(matrix_engine="sve", tile=(1, 32, 1)), target)
            self.assertIn("svsel_b", VectorCEmitter().emit(program))
            llvm = VectorLLVMEmitter().emit(program)
            self.assertRegex(llvm, r"select <vscale x 4 x i1> %\w+, <vscale x 4 x i1>")

    @unittest.skipUnless(os.environ.get("AKS_SME_TESTS") == "1", "requires allocated SVE machine")
    def test_native_predicate_composition(self):
        from aks.runtime import Compiler
        target = Target.host()
        with tempfile.TemporaryDirectory() as directory:
            retained = os.environ.get('AKS_TEST_ARTIFACTS')
            compiler = Compiler(cache_dir=str(Path(retained) / 'sve-predicate-select') if retained else directory)
            for dtype, numpy_type in (("f32", np.float32), ("i8", np.int8), ("u8", np.uint8), ("i32", np.int32)):
                values = (np.arange(213).reshape(3, 71) - 128).astype(numpy_type)[:, ::-1]
                kernel = expression(dtype)
                expected = kernel.interpret(x=values)[0]
                for backend in ("c", "llvm"):
                    executable = compiler.build(kernel, backend=backend,
                        schedule=Schedule(matrix_engine="sve", tile=(1, target.sve_bits // 32 * 3, 1)))
                    np.testing.assert_array_equal(executable(x=values)[0], expected)


if __name__ == "__main__": unittest.main()
