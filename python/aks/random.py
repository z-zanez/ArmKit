"""Stateless Philox4x32-10 expressions, independent of execution order."""

from .ir import Tensor, as_tensor
from .types import DType

__all__ = ['rand', 'randint']


def _signed(value):
    return value if value < 0x80000000 else value - 0x100000000


def _word(value, name, *, scalar=False):
    if not isinstance(value, Tensor):
        if type(value) is not int or not -0x80000000 <= value <= 0x7fffffff:
            raise TypeError(f'{name} must be an INT32 tensor or signed 32-bit Python integer')
        value = as_tensor(value, DType.I32)
    if value.dtype != DType.I32 or (scalar and value.shape):
        raise TypeError(f'{name} must be a scalar INT32' if scalar else f'{name} must be INT32')
    return value


def _unsigned_shift(value, count):
    return (value >> count) & ((1 << (32 - count)) - 1)


def _multiply_high_low(value, multiplier):
    # Split into 16-bit limbs so the shared INT32 IR needs neither UINT64 nor
    # target-specific multiply-high operations. All additions wrap modulo 2^32.
    low, high = value & 0xffff, _unsigned_shift(value, 16)
    p0 = low * (multiplier & 0xffff)
    p1 = high * (multiplier & 0xffff)
    p2 = low * (multiplier >> 16)
    p3 = high * (multiplier >> 16)
    carry = _unsigned_shift(p0, 16) + (p1 & 0xffff) + (p2 & 0xffff)
    upper = p3 + _unsigned_shift(p1, 16) + _unsigned_shift(p2, 16) + (carry >> 16)
    return upper, value * _signed(multiplier)


def _philox(counter, key):
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for round_index in range(10):
        hi0, lo0 = _multiply_high_low(c0, 0xd2511f53)
        hi1, lo1 = _multiply_high_low(c2, 0xcd9e8d57)
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
        if round_index != 9:
            k0, k1 = k0 + _signed(0x9e3779b9), k1 + _signed(0xbb67ae85)
    return c0, c1, c2, c3


def randint(seed, offsets):
    """INT32 random bits from scalar INT32 seed and INT32 element offsets.

    Uses word zero of Philox4x32-10(counter=(offset,0,0,0), key=(seed,0)).
    Negative arguments preserve their unsigned 32-bit bit pattern. Reusing a
    seed/offset repeats the result; this function has no mutable RNG state.
    """
    seed = _word(seed, 'seed', scalar=True)
    offsets = _word(offsets, 'offsets')
    zero = as_tensor(0, DType.I32)
    return _philox((offsets, zero, zero, zero), (seed, zero))[0]


def rand(seed, offsets):
    """Uniform FP32 values in [0,1), using the upper 24 bits of randint.

    This is a numerical RNG, not a cryptographic generator. The mapping is
    explicit and is not claimed to reproduce another framework's sequence.
    """
    return _unsigned_shift(randint(seed, offsets), 8).cast(DType.F32) * (2.0 ** -24)
