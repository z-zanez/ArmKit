"""Exact reference for SME BF16 dot products with FPCR.EBF cleared.

The standard BF16 path flushes subnormals and rounds inexact results to odd.
"""
from fractions import Fraction

import numpy as np


def unpack(bits, width):
    fraction_bits = width - 9
    sign = bits >> (width - 1)
    exponent = bits >> fraction_bits & 255
    fraction = bits & ((1 << fraction_bits) - 1)
    if exponent == 0:
        return 'finite', sign, Fraction(0)
    if exponent == 255:
        return ('nan' if fraction else 'inf'), sign, Fraction(0)
    value = Fraction((1 << fraction_bits) + fraction) * Fraction(2) ** (exponent - 127 - fraction_bits)
    return 'finite', sign, -value if sign else value


def round_odd(value, zero_sign=0):
    if not value:
        return zero_sign << 31
    sign = int(value < 0)
    value = abs(value)
    if value < Fraction(2) ** -126:
        return sign << 31
    if value >= Fraction(2) ** 128:
        return sign << 31 | 0x7f800000
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < Fraction(2) ** exponent:
        exponent -= 1
    scaled = value / Fraction(2) ** (exponent - 23)
    mantissa, remainder = divmod(scaled.numerator, scaled.denominator)
    if remainder:
        mantissa |= 1
    return sign << 31 | (exponent + 127) << 23 | (mantissa & 0x7fffff)


def multiply(a, b):
    ka, sa, va = unpack(a, 16)
    kb, sb, vb = unpack(b, 16)
    if 'nan' in (ka, kb):
        return 0x7fc00000
    if ka == 'inf' or kb == 'inf':
        if (ka == 'finite' and not va) or (kb == 'finite' and not vb):
            return 0x7fc00000
        return (sa ^ sb) << 31 | 0x7f800000
    return round_odd(va * vb, sa ^ sb)


def add(a, b):
    ka, sa, va = unpack(a, 32)
    kb, sb, vb = unpack(b, 32)
    if 'nan' in (ka, kb) or ka == kb == 'inf' and sa != sb:
        return 0x7fc00000
    if ka == 'inf':
        return a
    if kb == 'inf':
        return b
    return round_odd(va + vb, sa if not va and not vb and sa == sb else 0)


def reference(a, b):
    av, bv = a.view('u2'), b.view('u2')
    m, k = a.shape
    n = b.shape[1]
    result = np.zeros((m, n), 'u4')
    for i in range(m):
        for j in range(n):
            acc = 0
            for q in range(0, k, 2):
                first = multiply(int(av[i, q]), int(bv[q, j]))
                second = multiply(int(av[i, q + 1]), int(bv[q + 1, j])) if q + 1 < k else 0
                acc = add(acc, add(first, second))
            result[i, j] = acc
    return result.view('f4')
