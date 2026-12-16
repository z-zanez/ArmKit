"""Predicated FP32 elementary functions shared by both SVE emitters."""

# Range-reduction/FEXPA dataflow adapted from Arm optimized-routines expf.c.
# Copyright (c) 2019-2026, Arm Limited. Distributed under the MIT license in
# native/sve-exp.LICENSE. Modified for shared IR, bounded residual polynomials,
# predication, NaN propagation and guarded vector exponent correction.

from .lowering import Instruction


# FP32 coefficient encodings specified by FEXPA, retained for independent tests.
EXP2_FRACTION_BITS = (
    0x3f800000, 0x3f8164d2, 0x3f82cd87, 0x3f843a29, 0x3f85aac3, 0x3f871f62, 0x3f88980f, 0x3f8a14d5,
    0x3f8b95c2, 0x3f8d1adf, 0x3f8ea43a, 0x3f9031dc, 0x3f91c3d3, 0x3f935a2b, 0x3f94f4f0, 0x3f96942d,
    0x3f9837f0, 0x3f99e046, 0x3f9b8d3a, 0x3f9d3eda, 0x3f9ef532, 0x3fa0b051, 0x3fa27043, 0x3fa43516,
    0x3fa5fed7, 0x3fa7cd94, 0x3fa9a15b, 0x3fab7a3a, 0x3fad583f, 0x3faf3b79, 0x3fb123f6, 0x3fb311c4,
    0x3fb504f3, 0x3fb6fd92, 0x3fb8fbaf, 0x3fbaff5b, 0x3fbd08a4, 0x3fbf179a, 0x3fc12c4d, 0x3fc346cd,
    0x3fc5672a, 0x3fc78d75, 0x3fc9b9be, 0x3fcbec15, 0x3fce248c, 0x3fd06334, 0x3fd2a81e, 0x3fd4f35b,
    0x3fd744fd, 0x3fd99d16, 0x3fdbfbb8, 0x3fde60f5, 0x3fe0ccdf, 0x3fe33f89, 0x3fe5b907, 0x3fe8396a,
    0x3feac0c7, 0x3fed4f30, 0x3fefe4ba, 0x3ff28177, 0x3ff5257d, 0x3ff7d0df, 0x3ffa83b3, 0x3ffd3e0c,
)


def _exp_approximation(lowerer, predicate, value, body, corrected):
    l = lowerer

    def vector(number):
        return l.emit(body, 'arm_splat', 'vf32', l.const(body, number, 'f32'))

    def binary(op, left, right):
        return l.emit(body, 'arm_' + op, 'vf32', predicate, left, right)

    def fma(addend, left, right):
        return l.emit(body, 'arm_fma', 'vf32', predicate, addend, left, right)

    def select(condition, yes, no):
        return l.emit(body, 'arm_select', 'vf32', predicate, condition, yes, no)

    shift = vector(196735)
    encoded = fma(shift, value, vector(1.4426950408889634))
    count = binary('sub', encoded, shift)
    # The offset's FP32 spacing rounds n to multiples of 1/64 and encodes
    # the FEXPA coefficient/exponent without float-to-integer conversion.
    reduced = fma(value, count, vector(-0.693145751953125))
    reduced = fma(reduced, count, vector(-1.428606765330187e-6))
    if not corrected:
        # The fine ordinary interval permits a quadratic expm1 residual.
        square = binary('mul', reduced, reduced)
        polynomial = fma(reduced, square, vector(.5))
        scale = l.emit(body, 'arm_fexpa', 'vf32', encoded)
        return fma(scale, scale, polynomial)
    half = vector(1 / 2)
    polynomial = fma(half, reduced, vector(1 / 6))
    # Exponent rescaling is exact for ordinary normal results. Keep their
    # quadratic residual even when another lane requires exponent correction.
    magnitude = l.emit(body, 'arm_abs', 'vf32', predicate, value)
    ordinary = l.emit(body, 'arm_lt', 'vpred', predicate, magnitude, vector(87))
    polynomial = select(ordinary, half, polynomial)
    polynomial = fma(reduced, binary('mul', reduced, reduced), polynomial)
    positive = l.emit(body, 'arm_gt', 'vpred', predicate, value, vector(0))
    offset = select(positive, vector(32), vector(-32))
    scale = l.emit(body, 'arm_fexpa', 'vf32', binary('sub', encoded, offset))
    result = fma(scale, scale, polynomial)
    upper = l.emit(body, 'arm_splat_i32', 'vi32', l.const(body, 32, 'i32'))
    lower = l.emit(body, 'arm_splat_i32', 'vi32', l.const(body, -32, 'i32'))
    correction = l.emit(body, 'arm_integer_select', 'vi32', predicate, positive, upper, lower)
    return l.emit(body, 'arm_scale', 'vf32', predicate, result, correction)


def exp_f32(lowerer, predicate, value, body):
    l = lowerer

    def vector(block, number):
        return l.emit(block, 'arm_splat', 'vf32', l.const(block, number, 'f32'))

    def select(block, condition, yes, no):
        return l.emit(block, 'arm_select', 'vf32', predicate, condition, yes, no)

    def bounded(block, low, high):
        lo = l.emit(block, 'arm_gt', 'vpred', predicate, value, vector(block, low))
        hi = l.emit(block, 'arm_lt', 'vpred', predicate, value, vector(block, high))
        return l.emit(block, 'arm_logical_and', 'vpred', predicate, lo, hi)

    zero = vector(body, 0)
    bits = l.emit(body, 'arm_reinterpret_i32', 'vi32', value)
    mask = l.emit(body, 'arm_splat_i32', 'vi32', l.const(body, 0x7fffffff, 'i32'))
    magnitude = l.emit(body, 'arm_integer_and', 'vi32', predicate, bits, mask)
    limit = l.emit(body, 'arm_splat_i32', 'vi32', l.const(body, 0x42ae0000, 'i32'))
    special = l.emit(body, 'arm_integer_uge', 'vpred', predicate, magnitude, limit)
    fast_body = []
    # The ordinary branch proves all active lanes are inside the fast interval.
    fast = _exp_approximation(l, predicate, value, fast_body, False)
    needs_repair = l.emit(body, 'arm_any', 'bool', special)
    # Only vectors with exceptional lanes pay the exponent correction cost.
    # Both branches stay vector-only, so no scalar call clobbers hot constants.
    repair = []
    active = bounded(repair, -104, 89)
    safe = select(repair, active, value, zero)
    corrected = _exp_approximation(l, predicate, safe, repair, True)
    positive = l.emit(repair, 'arm_gt', 'vpred', predicate, value, zero)
    corrected = select(repair, active, corrected, select(repair, positive, vector(repair, float('inf')), zero))
    ordered = l.emit(repair, 'arm_eq', 'vpred', predicate, value, value)
    nan = l.emit(repair, 'arm_logical_not', 'vpred', predicate, ordered)
    nan_value = select(repair, nan, value, zero)
    quiet_nan = l.emit(repair, 'arm_add', 'vf32', predicate, nan_value, nan_value)
    corrected = select(repair, nan, quiet_nan, corrected)
    result = l.value('vf32')
    body.append(Instruction('if_values', args=(needs_repair, corrected, fast),
        attrs={'results': (result,), 'then_count': len(repair)}, body=repair + fast_body))
    return result


def exp_group_f32(l, predicate, values, body, consume=None):
    """Version a full vector group, keeping exceptional repair off its hot path."""
    from itertools import zip_longest

    def integer(x):
        return l.emit(body, 'arm_splat_i32', 'vi32', l.const(body, x, 'i32'))

    magnitude_mask, limit = integer(0x7fffffff), integer(0x42ae0000)  # abs(x) >= 87
    special = None
    for value in values:
        bits = l.emit(body, 'arm_reinterpret_i32', 'vi32', value)
        magnitude = l.emit(body, 'arm_integer_and', 'vi32', predicate, bits, magnitude_mask)
        current = l.emit(body, 'arm_integer_uge', 'vpred', predicate, magnitude, limit)
        special = current if special is None else l.emit(
            body, 'arm_logical_or', 'vpred', predicate, special, current)
    repair_needed = l.emit(body, 'arm_any', 'bool', special)
    ordinary = l.binary(body, 'eq', repair_needed, l.const(body, False, 'bool'), 'bool')
    chains, results = [], []
    for value in values:
        chain = []
        results.append(_exp_approximation(l, predicate, value, chain, False))
        chains.append(chain)
    # Each chain is pure and independent. Interleave its stages before consumers
    # so both backends see concurrent FEXPA/residual work, not guarded serial calls.
    fast = [ins for stage in zip_longest(*chains) for ins in stage if ins is not None]
    if consume is None:
        repair = []
        corrected = [exp_f32(l, predicate, value, repair) for value in values]
        merged = tuple(l.value('vf32') for _ in values)
        body.append(Instruction('if_values', args=(ordinary, *results, *corrected),
                                attrs={'results': merged, 'then_count': len(fast),
                                       'math_group': 'exp-values',
                                       'normal_exp_predicate': predicate}, body=fast + repair))
        return merged
    consume(fast, results)
    body.append(Instruction('if', args=(ordinary,), attrs={'math_group': 'exp-fast'}, body=fast))
    repair = []
    corrected = [exp_f32(l, predicate, value, repair) for value in values]
    consume(repair, corrected)
    body.append(Instruction('if', args=(repair_needed,), attrs={'math_group': 'exp-repair'}, body=repair))


def exp_notice(program, prefix):
    from pathlib import Path
    def uses(block):
        return any(ins.op == 'arm_fexpa' or uses(ins.body) for ins in block)
    if not (uses(program.setup) or uses(program.body)): return []
    return [prefix + ' ' + line for line in
            (Path(__file__).parent / 'native/sve-exp.LICENSE').read_text(encoding='utf-8').splitlines()]


# Arm optimized-routines logf coefficients, with its MIT notice in
# native/sve-log.LICENSE. Hexadecimal literals retain the published FP32 bits.
LOG_COEFFICIENTS = tuple(float.fromhex(v) for v in (
    '-0x1.3e737cp-3', '0x1.5a9aa2p-3', '-0x1.4f9934p-3', '0x1.961348p-3',
    '-0x1.00187cp-2', '0x1.555d7cp-2', '-0x1.ffffc8p-2'))


def _log_approximation(l, pg, encoding, body):
    def vf(x): return l.emit(body, 'arm_splat', 'vf32', l.const(body, x, 'f32'))
    def vi(x): return l.emit(body, 'arm_splat_i32', 'vi32', l.const(body, x, 'i32'))
    def fma(a, b, c): return l.emit(body, 'arm_fma', 'vf32', pg, a, b, c)
    exponent = l.emit(body, 'arm_shift_right_i32', 'vi32', pg, encoding, bits=23)
    n = l.emit(body, 'arm_i32_to_f32', 'vf32', pg, exponent)
    mantissa = l.emit(body, 'arm_integer_and', 'vi32', pg, encoding, vi(0x007fffff))
    mantissa = l.emit(body, 'arm_integer_add', 'vi32', pg, mantissa, vi(0x3f2aaaab))
    m = l.emit(body, 'arm_reinterpret_f32', 'vf32', mantissa)
    r = l.emit(body, 'arm_sub', 'vf32', pg, m, vf(1))
    r2 = l.emit(body, 'arm_mul', 'vf32', pg, r, r)
    c = [vf(value) for value in LOG_COEFFICIENTS]
    p = fma(c[2], r, c[1])
    q = fma(c[4], r, c[3])
    y = fma(c[6], r, c[5])
    p = fma(p, r2, c[0])
    q = fma(q, r2, p)
    y = fma(y, r2, q)
    p = fma(r, n, vf(float.fromhex('0x1.62e43p-1')))
    return fma(p, r2, y)


def log_f32(l, pg, value, body):
    def vf(b, x): return l.emit(b, 'arm_splat', 'vf32', l.const(b, x, 'f32'))
    def vi(b, x): return l.emit(b, 'arm_splat_i32', 'vi32', l.const(b, x, 'i32'))
    def select(b, condition, yes, no): return l.emit(b, 'arm_select', 'vf32', pg, condition, yes, no)
    def sub(b, a, c): return l.emit(b, 'arm_integer_sub', 'vi32', pg, a, c)

    bits = l.emit(body, 'arm_reinterpret_i32', 'vi32', value, math_function='log')
    difference = sub(body, bits, vi(body, 0x00800000))
    special = l.emit(body, 'arm_integer_uge', 'vpred', pg, difference, vi(body, 0x7f000000))
    needs_repair = l.emit(body, 'arm_any', 'bool', special)
    encoding = sub(body, bits, vi(body, 0x3f2aaaab))
    fast = _log_approximation(l, pg, encoding, body)
    repair = []
    zero = vf(repair, 0)
    positive = l.emit(repair, 'arm_gt', 'vpred', pg, value, zero)
    small = l.emit(repair, 'arm_lt', 'vpred', pg, value, vf(repair, 2**-126))
    subnormal = l.emit(repair, 'arm_logical_and', 'vpred', pg, positive, small)
    normalized = l.emit(repair, 'arm_mul', 'vf32', pg,
                        select(repair, subnormal, value, vf(repair, 1)), vf(repair, 2**23))
    normalized_bits = l.emit(repair, 'arm_reinterpret_i32', 'vi32', normalized)
    # Correct the integer exponent before polynomial evaluation, avoiding an
    # additional rounded subtraction of 23*ln(2) from the final FP32 result.
    adjusted = sub(repair, sub(repair, normalized_bits, vi(repair, 0x3f2aaaab)), vi(repair, 23 << 23))
    repaired_encoding = l.emit(repair, 'arm_integer_select', 'vi32', pg, subnormal, adjusted, encoding)
    corrected = _log_approximation(l, pg, repaired_encoding, repair)
    corrected = select(repair, positive, corrected, vf(repair, float('nan')))
    is_zero = l.emit(repair, 'arm_eq', 'vpred', pg, value, zero)
    corrected = select(repair, is_zero, vf(repair, -float('inf')), corrected)
    is_inf = l.emit(repair, 'arm_eq', 'vpred', pg, value, vf(repair, float('inf')))
    corrected = select(repair, is_inf, vf(repair, float('inf')), corrected)
    ordered = l.emit(repair, 'arm_eq', 'vpred', pg, value, value)
    nan = l.emit(repair, 'arm_logical_not', 'vpred', pg, ordered)
    nan_value = select(repair, nan, value, zero)
    quiet_nan = l.emit(repair, 'arm_add', 'vf32', pg, nan_value, nan_value)
    corrected = select(repair, nan, quiet_nan, corrected)
    result = l.value('vf32')
    body.append(Instruction('if_value', result, (needs_repair, corrected, fast), body=repair))
    return result


def log_notice(program, prefix):
    from pathlib import Path
    def uses(block):
        return any(ins.attrs.get('math_function') == 'log' or uses(ins.body) for ins in block)
    if not (uses(program.setup) or uses(program.body)): return []
    return [prefix + ' ' + line for line in
            (Path(__file__).parent / 'native/sve-log.LICENSE').read_text(encoding='utf-8').splitlines()]


# Minimax expm1 coefficients from Arm's SVE tanhf; see native/sve-tanh.LICENSE.
TANH_COEFFICIENTS = tuple(float.fromhex(v) for v in (
    '0x1.fffffep-2', '0x1.5554aep-3', '0x1.555736p-5',
    '0x1.12287cp-7', '0x1.6b55a2p-10'))
TANH_BOUND = float.fromhex('0x1.205966p+3')


def tanh_f32(l, pg, value, body):
    def vf(x): return l.emit(body, 'arm_splat', 'vf32', l.const(body, x, 'f32'))
    def op(name, a, b): return l.emit(body, 'arm_' + name, 'vf32', pg, a, b)
    def fma(a, b, c): return l.emit(body, 'arm_fma', 'vf32', pg, a, b, c)
    def select(condition, yes, no): return l.emit(body, 'arm_select', 'vf32', pg, condition, yes, no)

    zero, one = vf(0), vf(1)
    magnitude = l.emit(body, 'arm_abs', 'vf32', pg, value, math_function='tanh')
    ordinary = l.emit(body, 'arm_lt', 'vpred', pg, magnitude, vf(TANH_BOUND))
    safe = select(ordinary, value, zero)
    scaled = op('mul', safe, vf(float.fromhex('0x1.715476p+1')))
    exponent = l.emit(body, 'arm_cast', 'vi32', pg, scaled,
                      source='f32', target='i32', rounding='nearest_even')
    j = l.emit(body, 'arm_i32_to_f32', 'vf32', pg, exponent)
    f = fma(op('add', safe, safe), j, vf(-float.fromhex('0x1.62e4p-1')))
    f = fma(f, j, vf(-float.fromhex('0x1.7f7d1cp-20')))
    c = [vf(v) for v in TANH_COEFFICIENTS]
    f2 = op('mul', f, f)
    p12, p34 = fma(c[1], f, c[2]), fma(c[3], f, c[4])
    p = fma(p12, f2, p34)
    p = fma(c[0], f, p)
    p = fma(f, f2, p)
    scale = l.emit(body, 'arm_scale', 'vf32', pg, one, exponent)
    q = fma(op('sub', scale, one), p, scale)
    result = op('div', q, op('add', q, vf(2)))
    negative = l.emit(body, 'arm_lt', 'vpred', pg, value, zero)
    result = select(ordinary, result, select(negative, vf(-1), one))
    # tanh rounds to x here; preserve subnormals and the sign of zero exactly.
    tiny = l.emit(body, 'arm_lt', 'vpred', pg, magnitude, vf(2**-12))
    result = select(tiny, value, result)
    ordered = l.emit(body, 'arm_eq', 'vpred', pg, value, value)
    nan = select(ordered, zero, value)
    return select(ordered, result, op('add', nan, nan))


def tanh_notice(program, prefix):
    from pathlib import Path
    def uses(block):
        return any(ins.attrs.get('math_function') == 'tanh' or uses(ins.body) for ins in block)
    if not (uses(program.setup) or uses(program.body)): return []
    return [prefix + ' ' + line for line in
            (Path(__file__).parent / 'native/sve-tanh.LICENSE').read_text(encoding='utf-8').splitlines()]
