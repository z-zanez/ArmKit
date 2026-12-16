"""Fixed-width integer operations shared by scalar and vector lowering."""

INTEGER_BINARY = frozenset({'floor_div', 'modulo', 'bit_and', 'bit_or', 'bit_xor',
                            'shift_left', 'shift_right'})
INTEGER_OPS = INTEGER_BINARY | {'bit_not'}


def _unsigned_reciprocal(dividend, divisor):
    """Exact multiply-high quotient for proven nonnegative signed words."""
    from .reference_ranges import interval
    bounds = interval(dividend, {}, {})
    if bounds is None or bounds.low < 0 or bounds.high >= 1 << 31:
        return None
    # For m = ceil(2**p/d), x*m/2**p differs from x/d by less than
    # 1/d when x*(m*d - 2**p) < 2**p. Choose the smallest valid shift.
    # At floor(log2(d)) the inequality always holds for x < 2**31.
    for shift in range(divisor.bit_length()):
        scale = 1 << (32 + shift)
        multiplier = (scale + divisor - 1) // divisor
        if multiplier < 1 << 32 and bounds.high * (multiplier * divisor - scale) < scale:
            return multiplier, shift
    return None


def lower_integer(lowerer, node, args, body, predicate=None):
    vector = predicate is not None
    value_type, bool_type = ('vi32', 'vpred') if vector else ('i32', 'bool')

    def constant(value):
        scalar = lowerer.const(body, value, 'i32')
        return lowerer.emit(body, 'arm_splat_i32', value_type, scalar) if vector else scalar

    def emit(op, *operands):
        boolean = op in {'eq', 'ne', 'lt', 'logical_and', 'logical_or', 'logical_xor'}
        dtype = bool_type if boolean else value_type
        if vector:
            prefix = 'arm_' if op.startswith('logical_') else 'arm_integer_'
            return lowerer.emit(body, prefix + op, dtype, predicate, *operands)
        return lowerer.emit(body, op, dtype, *operands)

    if not vector:
        args = [lowerer.cast(body, arg, 'i32') for arg in args]
    a = args[0]
    op = node.op
    divisor = None
    if op in {'floor_div', 'modulo'}:
        rhs = node.args[1]
        if rhs.op == 'constant' and not rhs.shape:
            divisor = rhs.attr('value')
    if op == 'bit_not':
        result = emit('bit_xor', a, constant(-1))
    elif op in {'bit_and', 'bit_or', 'bit_xor'}:
        result = emit(op, *args)
    elif op in {'shift_left', 'shift_right'}:
        # Counts wrap to the storage width, not the widened execution width.
        count = emit('bit_and', args[1], constant(31 if node.dtype.value == 'i32' else 7))
        result = emit(op, a, count)
    elif (type(divisor) is int and 0 < divisor <= 0x7fffffff
          and divisor & (divisor - 1) == 0):
        # Arithmetic right shift rounds down, including for negative dividends.
        if op == 'floor_div':
            result = emit('shift_right', a, constant(divisor.bit_length() - 1))
        else:
            result = emit('bit_and', a, constant(divisor - 1))
    elif (vector and type(divisor) is int and 1 < divisor <= 0x7fffffff
          and (factor := _unsigned_reciprocal(node.args[0], divisor)) is not None):
        multiplier, shift = factor
        bits = multiplier if multiplier < 1 << 31 else multiplier - (1 << 32)
        quotient = emit('umul_high', a, constant(bits))
        if shift:
            quotient = emit('shift_right', quotient, constant(shift))
        result = quotient if op == 'floor_div' else emit('sub', a, emit('mul', quotient, args[1]))
    else:
        b = args[1]
        zero, one = constant(0), constant(1)
        zero_divisor = emit('eq', b, zero)
        overflow = emit('logical_and', emit('eq', a, constant(-2147483648)),
                        emit('eq', b, constant(-1)))
        exceptional = emit('logical_or', zero_divisor, overflow)
        safe_b = emit('select', exceptional, one, b)
        quotient = emit('trunc_div', a, safe_b)
        remainder = emit('sub', a, emit('mul', quotient, safe_b))
        different_sign = emit('logical_xor', emit('lt', a, zero), emit('lt', b, zero))
        adjust = emit('logical_and', emit('ne', remainder, zero), different_sign)
        if op == 'floor_div':
            result = emit('sub', quotient, emit('select', adjust, one, zero))
            result = emit('select', overflow, a, result)
            result = emit('select', zero_divisor, zero, result)
        else:
            result = emit('add', remainder, emit('select', adjust, b, zero))
            result = emit('select', overflow, zero, result)
            result = emit('select', zero_divisor, a, result)
    if vector:
        if node.dtype.value != 'i32':
            result = lowerer.emit(body, 'arm_cast', 'vi32', predicate, result,
                                  source='i32', target=node.dtype.value)
        return result
    return lowerer.cast(body, result, node.dtype.value)
