"""Compose row normalization from ordinary expressions and reusable reductions."""

import argparse
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.runtime import Compiler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("llvm", "c"), default="llvm")
    args = parser.parse_args()
    x = input_tensor("x", (7, 33))
    mean = x.sum(axis=1, keepdims=True) / 33
    centered = x - mean
    variance = (centered * centered).sum(axis=1, keepdims=True) / 33
    normalized = centered / (variance + 1e-5).sqrt()
    kernel = Kernel("row_normalization", (normalized, x.abs().max(axis=1)))
    target = Target.host()
    executable = Compiler().build(kernel, backend=args.backend,
        schedule=Schedule(matrix_engine="sve", tile=(1, target.sve_bits // 32 * 2, 1)))
    values = np.random.default_rng(941).standard_normal((7, 33)).astype(np.float32)
    values[0] = 2.
    actual, magnitude = executable(x=values)
    centered_reference = values - values.mean(axis=1, keepdims=True)
    reference = centered_reference / np.sqrt((centered_reference ** 2).mean(axis=1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(actual, reference, rtol=3e-5, atol=3e-5)
    np.testing.assert_array_equal(magnitude, np.abs(values).max(axis=1))
    print("ROW_NORMALIZATION_PASS", args.backend, "workspace_bytes=", executable.workspace_bytes)


if __name__ == "__main__": main()
