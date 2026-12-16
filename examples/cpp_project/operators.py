"""ArmKit DSL source; this is build-time code, not embedded Python."""
from aks import kernel


@kernel
def affine(x, scale=2.0):
    return x * scale + 1.0


@kernel
def matrix_product(a, b):
    return a @ b
