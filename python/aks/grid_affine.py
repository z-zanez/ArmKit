"""Whole-grid affine envelopes for disjoint ordinary memory accesses."""

from dataclasses import dataclass
import math

from .grid_intervals import Bounds, bounds, domain, evaluate, selected_extremum, singleton


@dataclass(frozen=True)
class AffineBounds(Bounds):
    coefficients: tuple
    grid: tuple
    residual: Bounds


def affine(coefficients, grid, residual):
    low, high = residual.low, residual.high
    for coefficient, extent in zip(coefficients, grid):
        offset = coefficient * (extent - 1)
        low += min(0, offset)
        high += max(0, offset)
    return AffineBounds(low, high, tuple(coefficients), tuple(grid), residual)


class GridAffineAnalysis:
    def __init__(self, grid):
        self.grid, self.accesses = tuple(grid), {}
        self.rectangles = {}

    def form(self, value, dtype=None):
        if isinstance(value, AffineBounds): return value
        interval = bounds(value, dtype)
        return None if interval is None else affine((0,) * len(self.grid), self.grid, interval)

    def coordinate(self, axis):
        return affine(tuple(int(i == axis) for i in range(len(self.grid))), self.grid, Bounds(0, 0))

    def linear(self, value, scale=1, offset=0):
        value = self.form(value)
        if value is None: return None
        ends = scale * value.residual.low + offset, scale * value.residual.high + offset
        return affine(tuple(scale * c for c in value.coefficients), self.grid, Bounds(min(ends), max(ends)))

    def add(self, left, right, sign=1):
        left, right = self.form(left), self.form(right)
        if left is None or right is None: return None
        right = self.linear(right, sign)
        return affine(tuple(a + b for a, b in zip(left.coefficients, right.coefficients)), self.grid,
                      Bounds(left.residual.low + right.residual.low, left.residual.high + right.residual.high))

    def divide(self, value, divisor):
        value = self.form(value)
        if divisor == 0 or value is None: return None
        if any(c % divisor for c in value.coefficients):
            ends = value.low // divisor, value.high // divisor
            return Bounds(min(ends), max(ends))
        ends = value.residual.low // divisor, value.residual.high // divisor
        return affine(tuple(c // divisor for c in value.coefficients), self.grid, Bounds(min(ends), max(ends)))

    def modulo(self, value, divisor):
        value = self.form(value)
        if divisor == 0 or value is None: return None
        if value.low // divisor == value.high // divisor:
            return self.linear(value, offset=-(value.low // divisor) * divisor)
        if all(c % divisor == 0 for c in value.coefficients):
            part = value.residual
            if part.low // divisor == part.high // divisor:
                ends = part.low % divisor, part.high % divisor
                return Bounds(min(ends), max(ends))
        return Bounds(0, divisor - 1) if divisor > 0 else Bounds(divisor + 1, 0)

    def join(self, left, right):
        if left is right: return left
        left, right = self.form(left), self.form(right)
        if left is None or right is None: return None
        if left.coefficients == right.coefficients:
            return affine(left.coefficients, self.grid,
                          Bounds(min(left.residual.low, right.residual.low),
                                 max(left.residual.high, right.residual.high)))
        return Bounds(min(left.low, right.low), max(left.high, right.high))

    def evaluate(self, node, values):
        args = [self.form(v, n.dtype) for v, n in zip(values, node.args)]
        op, result = node.op, None
        if args and all(a is not None for a in args):
            if op == 'add': result = self.add(*args)
            elif op == 'sub': result = self.add(*args, sign=-1)
            elif op == 'mul':
                for i in (0, 1):
                    scale = singleton(args[i])
                    if scale is not None:
                        result = self.linear(args[1-i], scale)
                        break
            elif op in ('reshape', 'transpose', 'broadcast_to', 'index', 'cast'):
                result = args[0]
            elif op in ('floor_div', 'modulo'):
                divisor = singleton(args[1])
                if divisor is not None:
                    result = (self.divide if op == 'floor_div' else self.modulo)(args[0], divisor)
            elif op == 'select':
                predicate = singleton(args[0])
                result = args[1] if predicate == 1 else args[2] if predicate == 0 else self.join(args[1], args[2])
                extremum = selected_extremum(node) if predicate is None else None
                if extremum is not None:
                    left, right = args[1:]
                    if left.coefficients == right.coefficients:
                        result = affine(left.coefficients, self.grid,
                            Bounds(extremum(left.residual.low, right.residual.low),
                                   extremum(left.residual.high, right.residual.high)))
                    else:
                        result = Bounds(extremum(left.low, right.low), extremum(left.high, right.high))
        # Preserve correlations only if every intermediate operation is no-wrap.
        limits = domain(node.dtype)
        if result is not None and limits is not None and limits.low <= result.low <= result.high <= limits.high:
            return result
        return evaluate(node, values)

    def map_view(self, value, node):
        if node.op == 'buffer_reshape': return value
        coordinates, stride = [], math.prod(node.shape)
        for extent in node.shape:
            stride //= extent
            coordinates.append(self.modulo(self.divide(value, stride), extent))
        source = node.args[0].shape
        if node.op == 'buffer_transpose':
            mapped = [None] * len(source)
            for axis, parent in enumerate(node.attr('axes')): mapped[parent] = coordinates[axis]
        elif node.op == 'buffer_broadcast_to':
            shift = len(node.shape) - len(source)
            mapped = [Bounds(0, 0) if extent == 1 else coordinates[axis + shift]
                      for axis, extent in enumerate(source)]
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
                    mapped.append(self.linear(coordinates[view_axis], step, start))
                    view_axis += 1
        result = Bounds(0, 0)
        for extent, coordinate in zip(source, mapped): result = self.add(self.linear(result, extent), coordinate)
        return result

    def record(self, node, args, values=None):
        root, indices = args[1:3]
        masked = dict(node.attrs).get('masked')
        if not math.prod(node.args[2].shape) or (masked and singleton(args[-2]) == 0): return
        size = math.prod(root.shape)
        if not size: return
        value = self.form(indices, node.args[2].dtype)
        if value.high < 0 or value.low >= size: return
        for view in reversed(root.views): value = self.map_view(value, view)
        accesses = self.accesses.setdefault(root.name, [])
        if values is not None and not root.views:
            from .grid_rectangular import rectangular_access
            rectangle = rectangular_access(node, root.shape, values, self)
            if rectangle is not None:
                self.rectangles[root.name, len(accesses)] = rectangle
        accesses.append((node.op == 'memory_write', self.form(value)))

    def separated(self, left, right):
        if left.high < right.low or right.high < left.low: return True
        if left.coefficients != right.coefficients: return False
        span = max(left.residual.high, right.residual.high) - min(left.residual.low, right.residual.low)
        # A mixed-radix separation certificate: the first differing axis exceeds
        # every possible displacement on all lower-stride axes and local lanes.
        axes = sorted((abs(c), n) for c, n in zip(left.coefficients, self.grid) if n > 1)
        for stride, extent in axes:
            if stride <= span: return False
            span += stride * (extent - 1)
        return True

    def proves_ownership(self, budget):
        from .grid_rectangular import separated_rectangles
        for name, accesses in self.accesses.items():
            for i, (write, left) in enumerate(accesses):
                for j, (other_write, right) in enumerate(accesses[i:], i):
                    if not write and not other_write: continue
                    budget.spend(1)
                    if not self.separated(left, right) and not separated_rectangles(
                            self.rectangles.get((name, i)), self.rectangles.get((name, j)), self.grid):
                        return False
        return True
