"""Shared ordinary-expression corpus for stencil compiler qualification."""
import numpy as np
from aks import Kernel, input_tensor


KINDS = ('heat', 'box', 'sparse', 'variable', 'coupled', 'laplace3d')
DTYPES = ('f64', 'f32', 'f16', 'bf16', 'i8')


def make_kernel(kind, dtype, shape, *, cast_before=False):
    halo = 2 if kind == 'sparse' else 1
    dilation = 2 if kind == 'dilated' else 1
    full = tuple(dilation*n + 2 * halo for n in shape)
    a = input_tensor('a', full, dtype)
    compute = 'i32' if dtype == 'i8' else ('f32' if dtype in ('f16', 'bf16') else dtype)
    if cast_before and dtype != compute:
        a = a.cast(compute)

    def view(v, offset):
        part = v[tuple(slice(halo + d, halo + d + dilation*n, dilation) for n, d in zip(shape, offset))]
        return part if part.dtype.value == compute else part.cast(compute)

    zero = (0,) * len(shape)
    center = view(a, zero)
    if kind in ('heat', 'laplace3d', 'dilated'):
        result = center * (-2 * len(shape))
        for axis in range(len(shape)):
            lo, hi = list(zero), list(zero)
            lo[axis], hi[axis] = -1, 1
            result = result + (view(a, lo) + view(a, hi))
        if kind == 'heat':
            result = center + result * (1 if compute == 'i32' else 0.125)
    elif kind in ('box', 'box3d'):
        from itertools import product
        result = None
        for offsets in product((-1, 0, 1), repeat=len(shape)):
            term = view(a, offsets) * (sum(offsets) + len(shape) + 1)
            result = term if result is None else result + term
    elif kind == 'sparse':
        result = (view(a, (-2, 0)) + view(a, (2, 0))) * 2 - center * 3
        result = result + view(a, (0, -2)) - view(a, (0, 2))
    elif kind == 'variable':
        c = input_tensor('c', full, compute)
        result = center
        for axis in range(len(shape)):
            off = list(zero)
            off[axis] = 1
            result = result + view(c, off) * (view(a, off) - center)
    elif kind == 'coupled':
        b = input_tensor('b', full, dtype)
        result = (view(a, (-1, 0)) + view(a, (1, 0))) * 2
        result = result - (view(b, (0, -1)) + view(b, (0, 1))) + center * view(b, zero)
    else:
        raise ValueError(kind)
    return Kernel('stencil_' + kind, result)


def values(kernel, seed=481, layout='plain'):
    rng = np.random.default_rng(seed)
    arrays = {}
    for node in kernel.inputs:
        shape = node.shape
        data = rng.normal(size=(*shape[:-1], shape[-1] * 2))
        if not node.dtype.floating:
            data = rng.integers(-8, 9, size=data.shape)
        data = data.astype(node.dtype.numpy_name)[..., ::2]
        if layout == 'plain':
            data = np.ascontiguousarray(data)
        elif layout == 'reverse':
            data = data[..., ::-1]
        elif layout == 'transpose':
            data = np.ascontiguousarray(data.swapaxes(0, -1)).swapaxes(0, -1)
        arrays[node.attr('name')] = data
    return arrays
