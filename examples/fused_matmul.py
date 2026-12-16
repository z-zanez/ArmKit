"""Run on an allocated Linux compute node with AKS_CC set to Clang."""

import numpy as np
from aks import Kernel, input_tensor
from aks.runtime import JITKernel

a = input_tensor("a", ("M", "K"))
b = input_tensor("b", ("K", "N"))
bias = input_tensor("bias", ("N",))
kernel = Kernel("matmul_bias_relu", (a @ b + bias).relu())

if __name__ == "__main__":
    rng = np.random.default_rng(123)
    inputs = {"a": rng.normal(size=(17, 23)).astype(np.float32),
              "b": rng.normal(size=(23, 19)).astype(np.float32),
              "bias": rng.normal(size=(19,)).astype(np.float32)}
    reference = kernel.interpret(**inputs)[0]
    for backend in ("llvm", "c"):
        function = JITKernel(kernel, backend=backend)
        actual = function(**inputs)[0]
        np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-5)
        print(backend, "PASS", actual.shape)
