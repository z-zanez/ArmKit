"""Byte-packed integer storage composed from ordinary tensor expressions."""

from .ir import Tensor, arange
from .source_memory import is_reference
from .types import DType, dimension_product


def _axis(value, bits, axis):
    if not isinstance(value, Tensor) or is_reference(value) or not value.shape:
        raise TypeError('bit packing requires a nonscalar tensor value')
    if type(bits) is not int or bits not in (1, 2, 4, 8):
        raise ValueError('packed field width must be 1, 2, 4 or 8 bits')
    if type(axis) is not int or not -len(value.shape) <= axis < len(value.shape):
        raise ValueError('packed storage axis out of range')
    axis %= len(value.shape)
    order = tuple(i for i in range(len(value.shape)) if i != axis) + (axis,)
    return value.transpose(*order), tuple(order.index(i) for i in range(len(order)))


def pack_bits(value, *, bits=4, axis=-1):
    """Store low bits in UINT8 bytes, low field first; zero-fill a partial byte.

    This is modulo integer storage, not quantization or saturating conversion.
    """
    value, order = _axis(value, bits, axis)
    if value.dtype.floating:
        raise TypeError('pack_bits requires integer or Boolean input')
    lanes = 8 // bits
    fields = value.cast('i32').window(-1, lanes, stride=lanes, padding=(0, lanes - 1))
    shifted = (fields & ((1 << bits) - 1)) << (arange(lanes) * bits)
    return shifted.sum(-1).cast('u8').transpose(*order)


def unpack_bits(storage, *, bits=4, axis=-1, count=None, signed=False):
    """Decode UINT8 bytes into UINT8 or sign-extended INT8 tensor values.

    count trims padding on the selected axis; omitted count decodes all fields.
    """
    storage, order = _axis(storage, bits, axis)
    if storage.dtype != DType.U8:
        raise TypeError('unpack_bits storage must be UINT8')
    if type(signed) is not bool:
        raise TypeError('packed signedness must be a compile-time Boolean')
    if count is not None and (type(count) is not int or not 0 <= count <= 2147483647):
        raise ValueError('packed logical count must be a nonnegative compile-time INT32 integer')
    lanes = 8 // bits
    size = dimension_product((storage.shape[-1], lanes))
    if count is not None and type(size) is int and count > size:
        raise ValueError('packed logical count exceeds storage capacity')
    fields = (storage.cast('i32').expand_dims(-1) >> (arange(lanes) * bits)) & ((1 << bits) - 1)
    value = fields.reshape(storage.shape[:-1] + (size,))
    # Checked take preserves the capacity check for symbolic and empty batches.
    if count is not None:
        value = value.take(arange(count), axis=-1)
    if signed:
        sign = 1 << (bits - 1)
        value = (value ^ sign) - sign
    return value.cast('i8' if signed else 'u8').transpose(*order)
