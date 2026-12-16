"""Real BF16 storage plus dependency-free IEEE conversion for code generation."""

import math
import struct


def bfloat16_dtype():
    import numpy as np
    try:
        import ml_dtypes
    except ImportError as error:
        raise ImportError('BF16 arrays require the bfloat16 extra: install armv9-kernel-system[bfloat16]') from error
    return np.dtype(ml_dtypes.bfloat16)


def is_numeric_storage(dtype):
    """Allow numeric scalars and real BF16, never arbitrary void records."""
    import numpy as np
    dtype = np.dtype(dtype)
    if dtype.fields is not None or dtype.subdtype is not None:
        return False
    return dtype.kind in 'biufc' or (dtype.name == 'bfloat16' and dtype == bfloat16_dtype())


def scalar_bits(value):
    """Round binary64 directly to BF16 using an odd intermediate, including ties."""
    value = float(value)
    try:
        raw = struct.pack('>f', value)
    except OverflowError:
        raw = struct.pack('>f', math.copysign(math.inf, value))
    bits = int.from_bytes(raw, 'big')
    narrowed = struct.unpack('>f', raw)[0]
    if math.isnan(value):
        return (bits >> 16) | 0x40
    if narrowed != value:
        if abs(narrowed) > abs(value):
            bits -= 1
        bits |= 1
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) & 0xffff


def scalar_value(value):
    return struct.unpack('>f', (scalar_bits(value) << 16).to_bytes(4, 'big'))[0]


def as_bfloat16(values):
    """Round directly to BF16; NumPy's registered double cast may double-round."""
    import numpy as np
    dtype = bfloat16_dtype()
    values = np.asarray(values)
    if values.dtype == dtype:
        return values
    wide = values.astype(np.float64)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        narrowed = wide.astype(np.float32)
        bits = narrowed.view(np.uint32)
        truncated = bits - (np.abs(narrowed.astype(np.float64)) > np.abs(wide)).astype(np.uint32)
        odd = truncated | np.uint32(1)
        bits = np.where(narrowed.astype(np.float64) != wide, odd, bits)
        upper = bits >> np.uint32(16)
        rounded = (bits + np.uint32(0x7fff) + (upper & np.uint32(1))) >> np.uint32(16)
        result = np.where(np.isnan(wide), upper | np.uint32(0x40), rounded).astype(np.uint16)
    return result.view(dtype)
