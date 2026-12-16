"""Recover bounded logical coordinates from a row-major index expression."""
from math import prod

from .masked_bounds import in_bounds


def logical_coordinates(index, mask, shape):
    """Recognize a bounded Horner expression without inspecting tensor values.

    Predicates constrain digits at the same broadcast coordinates. Do not look
    through reshape/transpose/index: those change the predicate's coordinates.
    Callers preserve original index effects unless separately proven total.
    """
    if (not shape or len(shape) > 16 or
            any(type(n) is not int or n <= 0 for n in shape) or
            prod(shape) > 2147483647):
        return None
    budget = 128

    def unwrap(node):
        nonlocal budget
        while node.op == 'broadcast_to' and budget:
            budget -= 1
            node = node.args[0]
        return node

    def constant(node, expected):
        node = unwrap(node)
        if node.dtype.value != 'i32' or node.shape:
            return False
        if node.op == 'constant':
            return node.attr('value') == expected
        if node.op == 'axis_extent':
            size = node.args[0].shape[node.attr('axis')]
            return type(size) is int and size == expected
        return False

    digits = []
    remaining = unwrap(index)
    for extent in reversed(shape):
        if not budget or remaining.op != 'add' or remaining.dtype.value != 'i32':
            return None
        match = None
        for product, digit in (remaining.args, tuple(reversed(remaining.args))):
            product = unwrap(product)
            if product.op != 'mul' or product.dtype.value != 'i32':
                continue
            for prefix, stride in (product.args, tuple(reversed(product.args))):
                if constant(stride, extent) and in_bounds(digit, mask, extent):
                    match = prefix, digit
                    break
            if match is not None:
                break
        if match is None:
            return None
        remaining, digit = match
        digits.append(digit)
        remaining = unwrap(remaining)
        budget -= 1
    if not budget or not constant(remaining, 0):
        return None
    return tuple(reversed(digits))
