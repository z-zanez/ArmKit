"""Exact dyadic reference for single-rounding FP32/FP64 fused multiply-add."""

from fractions import Fraction
import math

import numpy as np


def _scalar(a, b, c, precision, minimum, maximum):
    a, b, c = float(a), float(b), float(c)
    if any(math.isnan(value) for value in (a, b, c)):
        return math.nan
    if math.isinf(a) or math.isinf(b):
        if a == 0 or b == 0:
            return math.nan
        product = math.copysign(math.inf, math.copysign(1, a) * math.copysign(1, b))
        return math.nan if math.isinf(c) and product != c else product
    if math.isinf(c):
        return c
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if not exact:
        negative = ((a == 0 or b == 0) and c == 0 and math.copysign(1, c) < 0
                    and math.copysign(1, a) != math.copysign(1, b))
        return -0.0 if negative else 0.0
    sign = -1 if exact < 0 else 1
    numerator, denominator = abs(exact.numerator), exact.denominator
    exponent = numerator.bit_length() - denominator.bit_length()
    if ((numerator < denominator << exponent) if exponent >= 0
            else (numerator << -exponent < denominator)):
        exponent -= 1
    # Round the exact dyadic value to the normal or subnormal destination grid.
    quantum = max(exponent, minimum) - precision + 1
    if quantum >= 0:
        denominator <<= quantum
    else:
        numerator <<= -quantum
    rounded, remainder = divmod(numerator, denominator)
    if 2 * remainder > denominator or (2 * remainder == denominator and rounded & 1):
        rounded += 1
    if rounded and rounded.bit_length() - 1 + quantum > maximum:
        return math.copysign(math.inf, sign)
    return math.copysign(math.ldexp(float(rounded), quantum), sign)


def reference_fma(a, b, c):
    arrays = np.broadcast_arrays(a, b, c)
    dtype = arrays[0].dtype
    if dtype not in (np.dtype('f4'), np.dtype('f8')) or any(value.dtype != dtype for value in arrays):
        raise TypeError('reference fma requires equal FP32 or FP64 types')
    limits = (24, -126, 127) if dtype.itemsize == 4 else (53, -1022, 1023)
    output = np.empty(arrays[0].shape, dtype=dtype)
    for index in np.ndindex(output.shape):
        output[index] = _scalar(*(value[index] for value in arrays), *limits)
    return output
