"""Compose rowwise symmetric quantization and dequantization in the DSL."""

import argparse
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, select
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("llvm", "c"), default="llvm")
    args = parser.parse_args()
    x = input_tensor("x", (7, 67))
    maximum = x.abs().max(axis=1, keepdims=True)
    scale = select(maximum > 0, maximum / 127., 1.)
    quantized = (x / scale).cast("i8", rounding="nearest_even", saturate=True)
    kernel = Kernel("row_quantization", (quantized, scale, quantized.cast("f32") * scale))
    target = Target.host()
    executable = Compiler().build(kernel, backend=args.backend,
        schedule=Schedule(matrix_engine="sve", tile=(1, target.sve_bits // 32 * 2, 1)))
    values = np.random.default_rng(942).standard_normal((7, 67)).astype(np.float32)
    values[0] = 0
    q, scales, restored = executable(x=values)
    maxima = np.abs(values).max(axis=1, keepdims=True)
    expected_scales = np.where(maxima > 0, maxima / np.float32(127), np.float32(1))
    expected_q = np.clip(np.rint(values / expected_scales), -128, 127).astype(np.int8)
    np.testing.assert_array_equal(q, expected_q)
    np.testing.assert_array_equal(scales, expected_scales)
    np.testing.assert_array_equal(restored, q.astype(np.float32) * scales)
    assert np.all(np.abs(restored - values) <= scales * .5001)
    print("ROW_QUANTIZATION_PASS", args.backend, "workspace_bytes=", executable.workspace_bytes)


if __name__ == "__main__": main()
