"""Rectangular logical accesses expanded into ordinary masked memory IR."""

from math import prod

from .ir import arange, as_tensor
from .types import DType, dimension_product


def block_coordinates(buffer, offsets, block_shape):
    from .source_memory import is_reference
    if not is_reference(buffer):
        raise TypeError('block access requires an explicit buffer reference')
    rank = len(buffer.shape)
    if not isinstance(offsets, (tuple, list)) or len(offsets) != rank:
        raise ValueError('block offsets must have one entry per buffer axis')
    if not isinstance(block_shape, (tuple, list)) or len(block_shape) != rank:
        raise ValueError('block shape must have one extent per buffer axis')
    if any(type(d) is not int or not 0 <= d <= 2147483647 for d in block_shape):
        raise ValueError('block extents must be nonnegative compile-time INT32 integers')
    block_shape = tuple(block_shape)
    if prod(block_shape) > 2147483647:
        raise ValueError('block element count must fit INT32')
    starts = tuple(as_tensor(offset, 'i32') for offset in offsets)
    if any(is_reference(o) or o.shape or o.dtype != DType.I32 for o in starts):
        raise TypeError('block offsets must be scalar INT32 values')
    extent = dimension_product(buffer.shape)
    if type(extent) is int:
        if extent > 2147483647:
            raise ValueError('block buffer element count must fit INT32')
        active = as_tensor(True, 'bool')
    else:
        # Keep the whole-domain check in the graph so specialization rejects
        # overflowing symbolic products before any INT32 address arithmetic.
        active = buffer.reshape((extent,)).extent(0) >= 0
    index = as_tensor(0, 'i32')
    for axis, (start, width) in enumerate(zip(starts, block_shape)):
        size = buffer.shape[axis]
        size = as_tensor(size, 'i32') if type(size) is int else buffer.extent(axis)
        lane_shape = (1,) * axis + (width,) + (1,) * (rank - axis - 1)
        coordinate = start + arange(width).reshape(lane_shape)
        active = active & (coordinate >= 0) & (coordinate < size)
        index = index * size + coordinate
    # Valid coordinates cannot overflow: their flattened domain fits INT32.
    # Overflow from an invalid positive start wraps negative, never into a
    # valid coordinate, because lane offsets are nonnegative INT32 values.
    return index.broadcast_to(block_shape), active.broadcast_to(block_shape)
