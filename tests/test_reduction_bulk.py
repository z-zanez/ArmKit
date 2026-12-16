import os
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve


class ReductionBulkTests(unittest.TestCase):
    def test_full_loop_has_no_tail_predicate(self):
        target = Target("aarch64-linux-gnu", features=("sve",), sve_bits=512)
        for length in (0, 1, 16, 17, 63, 64, 65, 128, 129):
            x = input_tensor("x", (length,))
            program = lower_sve(Kernel("bulk", x.sum(order="reassociated")),
                                Schedule(matrix_engine="sve", tile=(1, 64, 1)), target)
            loop = next(op for op in program.body[0].body if op.op == "reduce_group")
            self.assertEqual(loop.attrs["extent"], length // 64)
            self.assertFalse(any(op.op in {"arm_predicate", "arm_select"} for op in loop.body))


@unittest.skipUnless(os.environ.get("AKS_SME_TESTS") == "1", "requires allocated SVE machine")
class NativeReductionBulkTests(unittest.TestCase):
    def test_exact_vector_boundaries(self):
        from aks.runtime import Compiler

        target = Target.host()
        lanes = target.sve_bits // 32
        with tempfile.TemporaryDirectory() as directory:
            compiler = Compiler(cache_dir=directory)
            for vectors in (1, 4):
                width = lanes * vectors
                for length in (0, lanes, width, 2 * width, 2 * width + 1):
                    x = input_tensor("x", (3, length))
                    values = ((np.arange(3 * length, dtype=np.float32) % 23 - 11) / 8).reshape(3, length)
                    kernel = Kernel("boundary", (x.sum(1, order="reassociated"),
                                                 x.abs().sum(1, order="reassociated")))
                    for backend in ("c", "llvm"):
                        executable = compiler.build(kernel, backend=backend,
                            schedule=Schedule(matrix_engine="sve", tile=(1, width, 1)))
                        actual_sum, actual_asum = executable(x=values)
                        np.testing.assert_array_equal(actual_sum, values.astype(np.float64).sum(1))
                        np.testing.assert_array_equal(actual_asum, np.abs(values).astype(np.float64).sum(1))


if __name__ == "__main__":
    unittest.main()
