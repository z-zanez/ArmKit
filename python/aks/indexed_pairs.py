"""Prove in-place tile ownership for elementwise recurrences with paired indices."""
from dataclasses import dataclass
from functools import lru_cache
from math import prod

from .constants import table_name


class _Unsupported(Exception):
    pass


def _i32(value):
    return ((value + (1 << 31)) % (1 << 32)) - (1 << 31)


@dataclass(frozen=True)
class Stage:
    bit: int
    outputs: tuple


def _stage(region, shape, states, iteration, tables):
    extent = shape[-1]
    full = extent - 1
    changed = 0

    @lru_cache(None)
    def scalar(node):
        if node.op == 'constant' and node.dtype.value == 'i32':
            return node.attr('value')
        if node.op == 'input' and node.attr('name') == 'iteration':
            return iteration
        if node.op == 'bit_not':
            return ~scalar(node.args[0])
        if node.op in ('add', 'sub', 'mul', 'shift_left'):
            a, b = map(scalar, node.args)
            if node.op == 'mul':
                return _i32(a*b)
            if node.op == 'shift_left':
                return _i32(a << (b & 31))
            return _i32(a + b if node.op == 'add' else a - b)
        raise _Unsupported

    @lru_cache(None)
    def index(node):
        """Represent the index as (coordinate & mask) ^ flips."""
        if (node.op == 'arange' and node.shape == (extent,) and node.attr('start') == 0
                and node.attr('step') == 1):
            return full, 0
        if node.op not in ('bit_and', 'bit_xor', 'bit_or', 'add'):
            raise _Unsupported
        left, right = node.args
        if not left.shape:
            left, right = right, left
        mask, flips = index(left)
        constant = scalar(right)
        if node.op == 'bit_and':
            return mask & constant, flips & constant
        if node.op == 'bit_xor':
            return mask, flips ^ constant
        if node.op == 'add' and (constant < 0 or (mask | flips) & constant):
            raise _Unsupported
        return mask & ~constant, flips | constant

    def state_number(node):
        if node.op != 'input' or node.shape != shape or node.dtype.value != 'f32':
            raise _Unsupported
        return states[node.attr('name')]

    @lru_cache(None)
    def expression(node):
        nonlocal changed
        op = node.op
        if op == 'input':
            return ('read', state_number(node), full, 0)
        if op == 'after':
            token, value = node.args
            if not (value.op == 'take' and token.op == 'assertion' and token.args[0].op == 'constant'
                    and token.args[0].attr('value') == 0 and token.args[1].op == 'bounds_check'
                    and token.args[1].attr('operation') == 'take'
                    and token.args[1].attr('axis') == value.attr('axis')
                    and token.args[1].args == value.args):
                raise _Unsupported
            return expression(value)
        if op == 'take':
            source, coordinates = node.args
            if node.attr('axis') != len(shape)-1 or coordinates.shape != (extent,):
                raise _Unsupported
            mask, flips = index(coordinates)
            if flips < 0 or flips > full:
                raise _Unsupported
            changed |= (full ^ mask) | flips
            return ('read', state_number(source), mask, flips)
        if op == 'select':
            condition, yes, no = node.args
            if condition.op not in ('eq', 'ne'):
                raise _Unsupported
            a, b = condition.args
            if not a.shape:
                a, b = b, a
            bits, flips = index(a)
            expected = scalar(b) ^ flips
            if not bits or bits & (bits-1) or expected not in (0, bits):
                raise _Unsupported
            changed |= bits
            low, high = expression(yes), expression(no)
            return ('select', low, high) if (expected == 0) == (condition.op == 'eq') else ('select', high, low)
        if op == 'constant' and node.dtype.value == 'f32':
            # Hex also distinguishes positive and negative zero in memoized expressions.
            return ('constant', float(node.attr('value')).hex())
        if op in ('add', 'sub', 'mul', 'div') and node.dtype.value == 'f32':
            return (op, *map(expression, node.args))
        if op == 'gather':
            table, coordinates, active, _ = node.args
            if (table not in tables or active.op != 'constant' or active.attr('value') is not True
                    or node.args[3].op != 'constant'):
                raise _Unsupported
            shift = 0
            if coordinates.op == 'shift_left':
                coordinates, amount = coordinates.args
                shift = scalar(amount) & 31
            mask, flips = index(coordinates)
            if flips < 0 or (mask | flips) << shift >= table.shape[0]:
                raise _Unsupported
            return ('table', tables[table], table.shape[0], mask, flips, shift)
        raise _Unsupported

    outputs = tuple(map(expression, region.outputs))
    if not changed or changed & (changed-1):
        raise _Unsupported
    return Stage(changed.bit_length()-1, outputs)


def analyze(node, region):
    shape = node.shape
    count = node.args[0]
    state_count = node.attr('state_count')
    initial = node.args[1:1+state_count]
    if (not shape or any(type(n) is not int or n < 1 for n in shape) or prod(shape) >= 2**31
            or shape[-1] & (shape[-1]-1) or count.op != 'constant'
            or not 0 < count.attr('value') <= 32
            or not 1 <= len(region.outputs) <= 2 or len(region.outputs) != state_count
            or any(n.shape != shape or n.dtype.value != 'f32' for n in (*region.outputs,*initial))):
        return None
    if (any(c.op not in ('input', 'constant') for c in node.args[1+state_count:])
            or not any(n.op == 'take' for n in region.nodes)):
        return None
    states = {f'state_{i}': i for i in range(len(region.outputs))}
    tables = {n: table_name('f32', n.attr('values')) for n in region.nodes
              if n.op == 'constant_table' and n.dtype.value == 'f32'}
    try:
        return tuple(_stage(region, shape, states, i, tables) for i in range(count.attr('value')))
    except (_Unsupported, KeyError):
        return None
