"""Conservative integer envelopes and compact ordinary-memory footprints."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Bounds:
    low: int
    high: int


def domain(dtype):
    if dtype.value == 'bool': return Bounds(0, 1)
    if dtype.value not in ('i8', 'u8', 'i32'): return None
    limits = np.iinfo(dtype.numpy_name)
    return Bounds(int(limits.min), int(limits.max))


def bounds(value, dtype=None):
    if isinstance(value, Bounds): return value
    if value is None: return None if dtype is None else domain(dtype)
    if isinstance(value, np.ndarray) and value.size and value.dtype.kind in 'biu':
        return Bounds(int(value.min()), int(value.max()))
    return None


def singleton(value):
    interval = bounds(value)
    return interval.low if interval is not None and interval.low == interval.high else None


def fit(low, high, dtype):
    limits = domain(dtype)
    if limits is None: return None
    if low < limits.low or high > limits.high: return limits
    return Bounds(int(low), int(high))


def selected_extremum(node):
    """Recognize integer min/max selects, including value-preserving effects."""
    return compared_extremum(node) if domain(node.dtype) is not None else None


def compared_extremum(node):
    """Recognize the select/comparison structure without changing its semantics."""
    def unwrap(value):
        while value.op == 'after': value = value.args[1]
        return value
    def same(left, right):
        left, right = unwrap(left), unwrap(right)
        return left is right or (left.op == right.op == 'constant'
            and left.dtype == right.dtype and left.shape == right.shape
            and left.attr('value') == right.attr('value'))
    if node.op != 'select': return None
    condition = unwrap(node.args[0])
    if condition.op not in ('lt', 'le', 'gt', 'ge'): return None
    left, right = condition.args
    yes, no = node.args[1:]
    if same(left, yes) and same(right, no):
        return min if condition.op in ('lt', 'le') else max
    if same(left, no) and same(right, yes):
        return max if condition.op in ('lt', 'le') else min
    return None


def evaluate(node, values):
    """Enclose every lane; wrapping arithmetic widens instead of assuming no-wrap."""
    if not math.prod(node.shape): return None
    args = [bounds(a, n.dtype) for a, n in zip(values, node.args)]
    op, dtype = node.op, node.dtype
    if domain(dtype) is None: return None
    if op == 'constant':
        value = node.attr('value')
        return fit(value, value, dtype)
    if op == 'arange':
        sequence = range(node.attr('start'), node.attr('stop'), node.attr('step'))
        return fit(min(sequence[0], sequence[-1]), max(sequence[0], sequence[-1]), dtype) if sequence else None
    if any(a is None for a in args): return None
    a = args[0] if args else None
    b = args[1] if len(args) > 1 else None
    if op in ('reshape', 'transpose', 'broadcast_to', 'index', 'cast'): return fit(a.low, a.high, dtype)
    if op == 'select':
        chosen = args[1] if a.low == a.high == 1 else args[2] if a.low == a.high == 0 else None
        extremum = selected_extremum(node)
        if chosen is None and extremum is not None:
            return fit(extremum(args[1].low, args[2].low),
                       extremum(args[1].high, args[2].high), dtype)
        return chosen or fit(min(args[1].low, args[2].low), max(args[1].high, args[2].high), dtype)
    if op == 'add': return fit(a.low+b.low, a.high+b.high, dtype)
    if op == 'sub': return fit(a.low-b.high, a.high-b.low, dtype)
    if op == 'mul':
        ends = [x*y for x in (a.low, a.high) for y in (b.low, b.high)]
        return fit(min(ends), max(ends), dtype)
    if op in ('shift_left', 'shift_right') and b.low == b.high:
        shift = b.low % (32 if dtype.value == 'i32' else 8)
        if op == 'shift_right':
            return fit(a.low >> shift, a.high >> shift, dtype)
        return fit(a.low * (1 << shift), a.high * (1 << shift), dtype)
    if op in ('floor_div', 'modulo') and b.low == b.high and b.low != 0:
        divisor = b.low
        if op == 'floor_div':
            ends = (a.low // divisor, a.high // divisor)
            return fit(min(ends), max(ends), dtype)
        if a.low // divisor == a.high // divisor:
            ends = (a.low % divisor, a.high % divisor)
            return fit(min(ends), max(ends), dtype)
        return fit(0, divisor-1, dtype) if divisor > 0 else fit(divisor+1, 0, dtype)
    if op == 'bit_and':
        for mask in (a, b):
            if mask.low == mask.high and mask.low >= 0: return fit(0, mask.low, dtype)
    if op in ('lt', 'le', 'gt', 'ge'):
        if op in ('gt', 'ge'): a, b = b, a
        strict = op in ('lt', 'gt')
        if (a.high < b.low if strict else a.high <= b.low): return Bounds(1, 1)
        if (a.low >= b.high if strict else a.low > b.high): return Bounds(0, 0)
        return Bounds(0, 1)
    if op in ('eq', 'ne'):
        same = a.low == a.high == b.low == b.high
        disjoint = a.high < b.low or b.high < a.low
        if same or disjoint:
            result = same if op == 'eq' else disjoint
            return Bounds(int(result), int(result))
        return Bounds(0, 1)
    if op == 'logical_not': return Bounds(1-a.high, 1-a.low)
    if op == 'logical_and': return Bounds(a.low & b.low, a.high & b.high)
    if op == 'logical_or': return Bounds(a.low | b.low, a.high | b.high)
    if op == 'logical_xor':
        values = [x ^ y for x in range(a.low, a.high+1) for y in range(b.low, b.high+1)]
        return Bounds(min(values), max(values))
    return domain(dtype)


class Offsets:
    """Union of inclusive integer intervals, with no element-sized allocation."""
    def __init__(self, intervals=()):
        result = []
        for low, high in sorted(intervals):
            if low > high: continue
            if result and low <= result[-1][1]+1:
                result[-1] = result[-1][0], max(high, result[-1][1])
            else: result.append((low, high))
        self.intervals = tuple(result)

    @classmethod
    def points(cls, points): return cls((int(p), int(p)) for p in points)

    def __bool__(self): return bool(self.intervals)
    def __or__(self, other): return Offsets((*self.intervals, *other.intervals))

    def isdisjoint(self, other):
        left, right = iter(self.intervals), iter(other.intervals)
        a, b = next(left, None), next(right, None)
        while a is not None and b is not None:
            if a[1] < b[0]: a = next(left, None)
            elif b[1] < a[0]: b = next(right, None)
            else: return False
        return True


def map_view(interval, node):
    """Map a flattened view envelope into its parent's C-order index space."""
    if node.op == 'buffer_reshape': return interval
    coordinates, stride = [], math.prod(node.shape)
    for extent in node.shape:
        stride //= extent
        low, high = interval.low // stride, interval.high // stride
        coordinates.append(Bounds(low % extent, high % extent) if low // extent == high // extent
                           else Bounds(0, extent-1))
    source = node.args[0].shape
    if node.op == 'buffer_transpose':
        mapped = [None] * len(source)
        for axis, parent in enumerate(node.attr('axes')): mapped[parent] = coordinates[axis]
    elif node.op == 'buffer_broadcast_to':
        shift = len(node.shape)-len(source)
        mapped = [Bounds(0, 0) if extent == 1 else coordinates[axis+shift] for axis, extent in enumerate(source)]
    else:
        mapped, parent_axis, view_axis = [], 0, 0
        for descriptor in node.attr('index'):
            if descriptor[0] == 'newaxis':
                view_axis += 1
                continue
            extent = source[parent_axis]
            parent_axis += 1
            if descriptor[0] == 'integer':
                coordinate = descriptor[1] % extent
                mapped.append(Bounds(coordinate, coordinate))
            else:
                start, _, step = slice(*descriptor[1:]).indices(extent)
                coordinate = coordinates[view_axis]
                ends = start+coordinate.low*step, start+coordinate.high*step
                mapped.append(Bounds(min(ends), max(ends)))
                view_axis += 1
    low = high = 0
    for extent, coordinate in zip(source, mapped):
        low, high = low*extent+coordinate.low, high*extent+coordinate.high
    return Bounds(low, high)
