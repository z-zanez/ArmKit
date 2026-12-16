"""Aligned INT32 index groups, independent of pointer bounds and storage layout."""
from dataclasses import dataclass
from math import gcd


_WORD = 1 << 32


@dataclass(frozen=True)
class IndexGroup:
    increment: int
    modulus: int
    residue: int


def group_facts(analysis, node, axis, lanes, depth):
    """Prove a modular delta and lane-zero congruence in aligned groups.

    The modulus divides 2**32, so signed wrap preserves the congruence.
    Group bases may differ; this is not whole-axis constancy or uniqueness.
    """
    def fact(step, modulus=1, residue=0):
        return IndexGroup(analysis._wrap(step), modulus, residue % modulus)

    def get(value, selected):
        return analysis._group_facts(value, selected, lanes, depth)

    def projected(value):
        return get(value, axis - len(node.shape) + len(value.shape))

    def constant(value):
        span = analysis._value_range(value)
        return span.low if span is not None and span.low == span.high else None

    step = analysis.increment(node, axis, depth)
    fallback = None if step is None else fact(step)
    if node.op == 'constant':
        return fact(0, _WORD, node.attr('value'))
    op = node.op
    # Uniform expressions can still carry alignment, e.g. a scalar offset
    # multiplied by a vector-width multiple. Do not infer aligned iteration
    # positions for a different or singleton axis.
    if (axis < 0 or node.shape[axis] == 1) and op in {
            'arange', 'axis_indices', 'transpose', 'reshape'}:
        return fallback
    if op in {'arange', 'axis_indices'}:
        step = node.attr('step') if op == 'arange' else 1
        start = node.attr('start') if op == 'arange' else 0
        return fact(step, gcd(step * lanes, _WORD), start)
    if op == 'after':
        return get(node.args[1], axis)
    if op == 'broadcast_to':
        return projected(node.args[0])
    if op == 'transpose':
        return get(node.args[0], node.attr('axes')[axis])
    if op == 'cast' and node.dtype == node.args[0].dtype:
        return projected(node.args[0])
    if op == 'reshape':
        source = node.args[0]
        from .sve_reduction import unit_reshape_axes
        mapped = unit_reshape_axes(node.shape, source.shape)
        if mapped is not None and axis in mapped:
            return get(source, mapped[axis])
        if (axis == len(node.shape)-1 and source.shape and
                all(type(size) is int for size in source.shape) and
                node.shape[axis] > 0 and node.shape[axis] % lanes == 0 and
                source.shape[-1] % node.shape[axis] == 0):
            return get(source, len(source.shape)-1)
        return fallback
    if op in {'add', 'sub'}:
        a, b = (projected(arg) for arg in node.args)
        if a is not None and b is not None:
            sign = 1 if op == 'add' else -1
            return fact(a.increment + sign*b.increment, gcd(a.modulus, b.modulus),
                        a.residue + sign*b.residue)
    if op == 'mul':
        for i, arg in enumerate(node.args):
            scale = constant(arg)
            value = projected(node.args[1-i])
            if scale is not None and value is not None:
                return fact(value.increment * scale, gcd(value.modulus * scale, _WORD),
                            value.residue * scale)
    if op == 'select' and analysis.increment(node.args[0], axis-len(node.shape)+len(node.args[0].shape), depth) == 0:
        a, b = (projected(arg) for arg in node.args[1:])
        if a is not None and b is not None and a.increment == b.increment:
            return fact(a.increment, gcd(a.modulus, b.modulus, a.residue-b.residue), a.residue)
    if op in {'floor_div', 'modulo', 'shift_left', 'shift_right', 'bit_and'}:
        source, divisor = node.args[0], constant(node.args[1])
        if op == 'bit_and' and divisor is None:
            source, divisor = node.args[1], constant(node.args[0])
        value = projected(source)
        if divisor is None or value is None:
            return fallback
        if op in {'shift_left', 'shift_right'}:
            divisor = 1 << (divisor % 32)
            if op == 'shift_left':
                return fact(value.increment * divisor, gcd(value.modulus * divisor, _WORD),
                            value.residue * divisor)
            op = 'floor_div'
        if op == 'bit_and':
            if divisor == -1:
                return value
            divisor, op = divisor+1, 'modulo'
        if divisor <= 0 or divisor & (divisor-1) or divisor > 1 << 31:
            return fallback
        if divisor == 1:
            return value if op == 'floor_div' else fact(0, _WORD)
        alignment = gcd(value.modulus, divisor)
        first = value.residue % alignment
        last = first + value.increment * (lanes-1)
        # No group may cross a remainder or signed-wrap boundary.
        if 0 <= min(first, last) and max(first, last) < alignment:
            if op == 'floor_div':
                return fact(0, max(1, value.modulus // divisor), value.residue // divisor)
            modulus = _WORD if value.modulus >= divisor else value.modulus
            return fact(value.increment, modulus, value.residue % divisor)
        if value.increment % divisor == 0:
            span = analysis._value_range(source)
            no_wrap = span is not None and span.high-span.low < _WORD-abs(value.increment)
            if op == 'floor_div' and no_wrap:
                return fact(value.increment // divisor, max(1, value.modulus // divisor),
                            value.residue // divisor)
            if op == 'modulo':
                modulus = _WORD if value.modulus >= divisor else value.modulus
                return fact(0, modulus, value.residue % divisor)
    return fallback
