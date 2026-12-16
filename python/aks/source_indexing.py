"""Proven leading-axis accesses expressed as immutable gather/scatter values."""
from contextlib import contextmanager
from contextvars import ContextVar
import math

_RANGES = ContextVar('source_index_ranges', default={})


@contextmanager
def induction_range(index, count):
    ranges = dict(_RANGES.get())
    if type(count) is int and count >= 0:
        ranges[index] = (0, count - 1)
    token = _RANGES.set(ranges)
    try:
        yield
    finally:
        _RANGES.reset(token)


def interval(node):
    if node in _RANGES.get(): return _RANGES.get()[node]
    if node.dtype.value != 'i32' or node.shape: return None
    if node.op == 'constant': return (node.attr('value'),) * 2
    if node.op not in {'add', 'sub', 'mul'}: return None
    left, right = (interval(value) for value in node.args)
    if left is None or right is None: return None
    if left[0] > left[1] or right[0] > right[1]: return 0, -1
    if node.op == 'add': bounds = left[0] + right[0], left[1] + right[1]
    elif node.op == 'sub': bounds = left[0] - right[1], left[1] - right[0]
    else:
        products = [first * second for first in left for second in right]
        bounds = min(products), max(products)
    return bounds if -2**31 <= bounds[0] <= bounds[1] < 2**31 else None


def logical_view(value, shape):
    if value.shape == shape: return value
    while value.op == 'reshape': value = value.args[0]
    return value if value.shape == shape else value.reshape(shape)


def coordinates(source, key):
    from .ir import Tensor, arange, as_tensor
    from .source_memory import is_reference
    if is_reference(source): raise TypeError('row indexing requires an immutable Tensor')
    if not source.shape or any(type(size) is not int for size in source.shape):
        raise ValueError('row indexing requires a concrete non-scalar shape')
    if isinstance(key, tuple):
        if not key or len(key) > len(source.shape) or any(not isinstance(part, slice) or part != slice(None) for part in key[1:]):
            raise TypeError('dynamic indexing supports a leading integer and full trailing slices')
        key = key[0]
    length = source.shape[0]
    if type(key) is int:
        if not -length <= key < length: raise IndexError('row index out of bounds')
        key = as_tensor(key + length if key < 0 else key, 'i32')
    if not isinstance(key, Tensor) or key.shape or key.dtype.value != 'i32':
        raise TypeError('row index must be scalar INT32')
    bounds = interval(key)
    if bounds is None or (bounds[0] <= bounds[1] and not 0 <= bounds[0] <= bounds[1] < length):
        raise ValueError('cannot prove row index in bounds; use static range or explicit take/gather/scatter')
    width, size = math.prod(source.shape[1:]), math.prod(source.shape)
    if size >= 2**31: raise ValueError('row indexing requires fewer than 2**31 elements')
    index = key if len(source.shape) == 1 else key * width + arange(width)
    return logical_view(source, (size,)), index


def read(source, key):
    from .ir import gather
    flat, index = coordinates(source, key)
    return logical_view(gather(flat, index), source.shape[1:])


def updated(source, key, value):
    from .ir import as_tensor, scatter
    flat, index = coordinates(source, key)
    value = as_tensor(value, source.dtype)
    if value.dtype != source.dtype: raise TypeError('updated value dtype must match')
    if value.shape != source.shape[1:]: value = value.broadcast_to(source.shape[1:])
    return logical_view(scatter(flat, index, logical_view(value, index.shape)), source.shape)
