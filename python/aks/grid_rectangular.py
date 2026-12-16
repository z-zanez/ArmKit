"""Masked Cartesian coordinates preserve separation at incomplete tile edges."""
import math
from .grid_intervals import singleton


def _unwrap(node):
    while node.op == 'broadcast_to':
        node = node.args[0]
    return node


def _conjuncts(node):
    node = _unwrap(node)
    if node.op == 'logical_and':
        yield from _conjuncts(node.args[0])
        yield from _conjuncts(node.args[1])
    else:
        yield node


def rectangular_access(node, shape, values, analysis):
    """Recognize bounded row-major coordinates, without assuming a block API.

    Every coordinate must stay within its tensor dimension on active lanes.
    This makes flattening injective even when a padded tile crosses a row end.
    Coordinates retain affine coefficients only after the existing no-wrap proof.
    """
    from .grid_affine import AffineBounds
    if not shape or math.prod(shape) > 2147483647:
        return None
    index = _unwrap(node.args[2])
    coordinates = []
    for extent in reversed(shape):
        if index.op != 'add':
            return None
        prefix, coordinate = index.args
        if prefix.op != 'mul' or singleton(values.get(prefix.args[1])) != extent:
            return None
        coordinates.append(coordinate)
        index = _unwrap(prefix.args[0])
    if singleton(values.get(index)) != 0:
        return None
    predicates = tuple(_conjuncts(node.args[-2])) if dict(node.attrs).get('masked', False) else ()
    result = []
    for coordinate, extent in zip(reversed(coordinates), shape):
        value = values.get(coordinate)
        if not isinstance(value, AffineBounds):
            value = analysis.form(value, coordinate.dtype)
        if value is None:
            return None
        lower, upper = value.low >= 0, value.high < extent
        for predicate in predicates:
            if predicate.op not in ('ge', 'gt', 'le', 'lt'):
                continue
            left, right = predicate.args
            op = predicate.op
            if _unwrap(right) == _unwrap(coordinate):
                left, right = right, left
                op = {'ge': 'le', 'gt': 'lt', 'le': 'ge', 'lt': 'gt'}[op]
            if _unwrap(left) != _unwrap(coordinate):
                continue
            bound = singleton(values.get(right))
            if bound is None:
                continue
            lower |= (op == 'ge' and bound >= 0) or (op == 'gt' and bound >= -1)
            upper |= (op == 'lt' and bound <= extent) or (op == 'le' and bound < extent)
        if not lower or not upper:
            return None
        result.append(value)
    return tuple(result)


def separated_rectangles(left, right, grid):
    if left is None or right is None or len(left) != len(right):
        return False
    # Every differing program axis has an independently separating coordinate.
    # Other grid axes cannot cancel its displacement, and active coordinates
    # cannot carry into neighboring tensor dimensions during flattening.
    for axis, extent in enumerate(grid):
        if extent <= 1:
            continue
        for a, b in zip(left, right):
            if a.coefficients != b.coefficients or not a.coefficients[axis]:
                continue
            if any(c for i, c in enumerate(a.coefficients) if i != axis and grid[i] > 1):
                continue
            span = max(a.residual.high, b.residual.high) - min(a.residual.low, b.residual.low)
            if abs(a.coefficients[axis]) > span:
                break
        else:
            return False
    return True
