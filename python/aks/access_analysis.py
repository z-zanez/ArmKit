"""Shared affine read facts, independent of scheduling and code emission.

Input strides remain runtime values. A stride multiplier is not a pointer
alignment promise, and read constancy is not expression-value constancy.
"""
from dataclasses import dataclass
import math

from .indexing import index_map


@dataclass(frozen=True)
class AxisStride:
    input_axis: int | None
    multiplier: int = 0

    @property
    def constant(self):
        return self.input_axis is None or self.multiplier == 0

    @property
    def multiple(self):
        """Guaranteed stride divisibility, not base-address alignment."""
        return abs(self.multiplier) if not self.constant else 0

    def evaluate(self, strides):
        return 0 if self.constant else strides[self.input_axis] * self.multiplier


CONSTANT_AXIS = AxisStride(None)


class IndexIncrementAnalysis:
    """Prove INT32 value increments along an axis, modulo 2**32.

    These are index-value facts, not input-storage strides or bounds proofs.
    Unknown data is never sampled. A zero increment also proves invariance.
    """

    def __init__(self, depth_limit=96):
        self._increments = {}
        self._uniform_increments = {}
        self._value_ranges = {}
        self._groups = {}
        self.depth_limit = depth_limit

    def increment(self, node, axis, _depth=0):
        if axis < 0 or (axis < len(node.shape) and node.shape[axis] == 1):
            return 0
        if (axis >= len(node.shape) or _depth >= self.depth_limit or
                any(type(d) is not int for d in node.shape)):
            return None
        key = node, axis
        if key not in self._increments:
            value = self._increment(node, axis, _depth + 1)
            self._increments[key] = None if value is None else self._wrap(value)
        return self._increments[key]

    @staticmethod
    def _wrap(value):
        return (value + 2**31) % 2**32 - 2**31

    def group_increment(self, node, axis, lanes):
        """Delta inside groups starting at multiples of lanes, not across groups."""
        if type(lanes) is not int or lanes < 1:
            raise ValueError('group size must be a positive integer')
        if node.dtype.value != 'i32':
            return None
        step = self.increment(node, axis)
        if step is not None:
            return step
        facts = self._group_facts(node, axis, lanes, 0)
        return None if facts is None else facts.increment

    def _group_facts(self, node, axis, lanes, depth):
        if (node.dtype.value != 'i32' or depth >= self.depth_limit or
                axis >= len(node.shape) or any(type(size) is not int for size in node.shape)):
            return None
        key = node, axis, lanes
        if key not in self._groups:
            from .index_groups import group_facts
            self._groups[key] = group_facts(self, node, axis, lanes, depth+1)
        return self._groups[key]

    def unique_lanes(self, node, axis, lanes, *, group_size=None):
        """Prove distinct INT32 values in a consecutive chunk, including wrap.

        The additive cycle has period 2**32/gcd(step, 2**32). This is a
        chunk-local fact, not a bounds or cross-row independence proof.
        Supplying group_size restricts starts to its aligned multiples.
        """
        if type(lanes) is not int or lanes < 1:
            raise ValueError('lane count must be a positive integer')
        if node.dtype.value != 'i32':
            return False
        if group_size is not None and (type(group_size) is not int or group_size < lanes):
            raise ValueError('aligned group size must cover all lanes')
        increment = (self.increment(node, axis) if group_size is None
                     else self.group_increment(node, axis, group_size))
        return (increment is not None and
                lanes <= (1 << 32) // math.gcd(increment, 1 << 32))

    def has_uniform_increment(self, node, axis, _depth=0):
        """Prove one modular increment per row, without assuming its value.

        This permits row-invariant runtime coefficients, not arbitrary index
        arrays. Consumers must still prove or guard uniqueness and bounds.
        """
        if node.dtype.value != 'i32' or _depth >= self.depth_limit:
            return False
        if self.increment(node, axis, _depth) is not None:
            return True
        if (axis < 0 or axis >= len(node.shape) or
                any(type(d) is not int for d in node.shape)):
            return False
        key = node, axis
        if key not in self._uniform_increments:
            self._uniform_increments[key] = self._uniform_increment(node, axis, _depth + 1)
        return self._uniform_increments[key]

    def _uniform_increment(self, node, axis, depth):
        def uniform(value, selected):
            return self.has_uniform_increment(value, selected, depth)

        def projected(value):
            return axis - len(node.shape) + len(value.shape)

        def invariant(value):
            return self.increment(value, projected(value), depth) == 0

        op = node.op
        if op == 'after':
            return uniform(node.args[1], axis)
        if op == 'broadcast_to':
            return uniform(node.args[0], projected(node.args[0]))
        if op == 'transpose':
            return uniform(node.args[0], node.attr('axes')[axis])
        if op == 'index':
            if any(type(d) is not int for d in node.args[0].shape):
                return False
            return all(uniform(node.args[0], source_axis)
                       for source_axis, (output_axis, _, _) in enumerate(
                           index_map(node.args[0].shape, node.attr('index')))
                       if output_axis == axis)
        if op == 'reshape':
            source = node.args[0]
            return (all(type(d) is int for d in source.shape) and bool(source.shape)
                    and axis == len(node.shape) - 1 and node.shape[axis] > 0
                    and source.shape[-1] % node.shape[axis] == 0
                    and uniform(source, len(source.shape) - 1))
        if op == 'cast' and node.dtype == node.args[0].dtype:
            return uniform(node.args[0], projected(node.args[0]))
        if op in {'add', 'sub'}:
            return all(uniform(arg, projected(arg)) for arg in node.args)
        if op == 'mul':
            return any(invariant(arg) and uniform(node.args[1-position], projected(node.args[1-position]))
                       for position, arg in enumerate(node.args))
        if op == 'select':
            return invariant(node.args[0]) and all(uniform(arg, projected(arg)) for arg in node.args[1:])
        return False

    def _increment(self, node, axis, depth):
        def step(value, selected):
            return self.increment(value, selected, depth)

        def projected(value):
            return step(value, axis - len(node.shape) + len(value.shape))

        op = node.op
        if op in {'constant', 'axis_extent'}:
            return 0
        if op in {'arange', 'axis_indices'}:
            return node.attr('step') if op == 'arange' else 1
        if op == 'after':
            return step(node.args[1], axis)
        if op == 'broadcast_to':
            return projected(node.args[0])
        if op == 'transpose':
            return step(node.args[0], node.attr('axes')[axis])
        if op == 'index':
            if any(type(d) is not int for d in node.args[0].shape):
                return None
            for source_axis, (output_axis, _, stride) in enumerate(
                    index_map(node.args[0].shape, node.attr('index'))):
                if output_axis == axis:
                    increment = step(node.args[0], source_axis)
                    return None if increment is None else increment * stride
            return 0
        if op == 'reshape':
            source = node.args[0]
            if any(type(d) is not int for d in (*source.shape, *node.shape)):
                return None
            if (axis == len(node.shape) - 1 and node.shape[axis] > 0 and source.shape
                    and source.shape[-1] % node.shape[axis] == 0):
                return step(source, len(source.shape) - 1)
            varying = [a for a, size in enumerate(source.shape) if size > 1]
            if not varying:
                return 0
            unit = step(source, varying[-1])
            if unit is None or any(step(source, a) != self._wrap(unit * math.prod(source.shape[a+1:]))
                                   for a in varying):
                return None
            return unit * math.prod(node.shape[axis+1:])
        if op == 'cast' and node.dtype == node.args[0].dtype:
            return projected(node.args[0])
        if op == 'select':
            condition, yes, no = (projected(arg) for arg in node.args)
            return yes if condition == 0 and yes == no else None
        if node.dtype.value not in {'i32', 'bool'}:
            return None
        if op in {'floor_div', 'modulo', 'shift_left', 'shift_right', 'bit_and', 'bit_or', 'bit_xor'}:
            return self._integer_increment(node, axis, depth)
        if op in {'add', 'sub', 'mul', 'lt', 'le', 'gt', 'ge', 'eq', 'ne',
                  'logical_and', 'logical_or', 'logical_xor', 'logical_not'}:
            increments = [projected(arg) for arg in node.args]
            if all(value == 0 for value in increments):
                return 0
            if op in {'add', 'sub'} and all(value is not None for value in increments):
                return increments[0] + (1 if op == 'add' else -1) * increments[1]
            if op == 'mul':
                for position, arg in enumerate(node.args):
                    while arg.op in {'after', 'broadcast_to', 'reshape'}:
                        arg = arg.args[1] if arg.op == 'after' else arg.args[0]
                    if arg.op == 'constant' and type(arg.attr('value')) is int:
                        other = increments[1-position]
                        if other is not None:
                            return arg.attr('value') * other
        return None

    def _value_range(self, node, depth=0):
        """Reuse integer envelopes; never inspect runtime input contents."""
        if depth >= self.depth_limit or any(type(n) is not int for n in node.shape):
            return None
        if node not in self._value_ranges:
            from .grid_intervals import domain, evaluate
            if node.op == 'after':
                result = self._value_range(node.args[1], depth+1)
            elif node.op not in {'constant', 'arange', 'input', 'reshape', 'transpose', 'broadcast_to',
                               'index', 'cast', 'select', 'add', 'sub', 'mul', 'floor_div', 'modulo',
                               'shift_left', 'shift_right', 'bit_and', 'bit_or', 'bit_xor',
                               'lt', 'le', 'gt', 'ge', 'eq', 'ne', 'logical_not', 'logical_and',
                               'logical_or', 'logical_xor'}:
                result = domain(node.dtype)
            else:
                result = evaluate(node, [self._value_range(arg, depth+1) for arg in node.args])
            self._value_ranges[node] = result
        return self._value_ranges[node]

    def _integer_increment(self, node, axis, depth):
        """Prove integer lane deltas without assuming signed arithmetic cannot wrap."""
        if node.dtype.value != 'i32':
            return None
        steps = [self.increment(arg, axis-len(node.shape)+len(arg.shape), depth) for arg in node.args]
        if steps == [0, 0]:
            return 0
        ranges = [self._value_range(arg) for arg in node.args]
        constants = [r.low if r is not None and r.low == r.high else None for r in ranges]
        step, divisor = steps[0], constants[1]
        op = node.op
        if op in {'shift_left', 'shift_right'} and divisor is not None:
            shift = divisor % 32
            if op == 'shift_left':
                return None if step is None else step * (1 << shift)
            divisor, op = 1 << shift, 'floor_div'
        if op in {'floor_div', 'modulo'} and divisor is not None:
            if divisor == 0:
                return 0 if op == 'floor_div' else step
            if abs(divisor) == 1:
                return (None if step is None else step * divisor) if op == 'floor_div' else 0
            span = ranges[0]
            if span is not None and span.low // divisor == span.high // divisor:
                return 0 if op == 'floor_div' else step
            if step is not None and step % divisor == 0:
                # A modular delta is an ordinary signed delta only if the
                # enclosing range rules out a jump across the wrap boundary.
                no_wrap = span is not None and span.high-span.low < (1 << 32)-abs(step)
                if op == 'floor_div':
                    return step // divisor if no_wrap else None
                if no_wrap or (1 << 32) % abs(divisor) == 0:
                    return 0
        if op in {'bit_and', 'bit_or', 'bit_xor'}:
            for position, mask in enumerate(constants):
                other = steps[1-position]
                if mask is None:
                    continue
                if op == 'bit_and':
                    if mask == -1:
                        return other
                    if mask == 0 or (mask > 0 and other is not None
                                     and other % (1 << mask.bit_length()) == 0):
                        return 0
                elif op == 'bit_or':
                    if mask == -1:
                        return 0
                    if mask == 0:
                        return other
                elif mask in (0, -1):
                    return None if other is None else other if mask == 0 else -other
        return None


@dataclass(frozen=True)
class InputView:
    leaf: object
    shape: tuple
    axes: tuple
    origin: tuple

    def stride(self, axis):
        return CONSTANT_AXIS if self.shape[axis] == 1 else self.axes[axis]

    def offset(self, coordinates, strides):
        start = sum(i * s for i, s in zip(self.origin, strides))
        return start + sum(i * self.stride(axis).evaluate(strides)
                           for axis, i in enumerate(coordinates))


@dataclass(frozen=True)
class ReadAccess:
    node: object
    view: InputView
    axes: tuple


class AccessAnalysis:
    """Compilation-local facts; never cache binding-dependent stride values."""

    def __init__(self):
        self._views = {}
        self._reads = {}

    def view(self, node):
        if node not in self._views:
            self._views[node] = self._view(node)
        return self._views[node]

    def _view(self, node):
        if node.op == 'input':
            return InputView(node, node.shape,
                             tuple(AxisStride(i, 1) for i in range(len(node.shape))),
                             (0,) * len(node.shape))
        if node.op not in {'transpose', 'index'}:
            return None
        parent = self.view(node.args[0])
        if parent is None:
            return None
        if node.op == 'transpose':
            return InputView(parent.leaf, node.shape,
                             tuple(parent.axes[i] for i in node.attr('axes')), parent.origin)
        if any(type(dim) is not int for dim in node.args[0].shape):
            return None
        axes, origin = [CONSTANT_AXIS] * len(node.shape), list(parent.origin)
        for source_axis, (output_axis, start, step) in enumerate(
                index_map(node.args[0].shape, node.attr('index'))):
            source = parent.stride(source_axis)
            if not source.constant:
                origin[source.input_axis] += start * source.multiplier
                if output_axis is not None:
                    axes[output_axis] = AxisStride(source.input_axis, step * source.multiplier)
        return InputView(parent.leaf, node.shape, tuple(axes), tuple(origin))

    def reads(self, node):
        """Maximal input views and their per-output-axis address increments.

        None means unproved, while () proves no input reads for this region.
        Effects, reductions, gathers and non-affine transformations are not
        traversed as pointwise expressions.
        """
        if node not in self._reads:
            self._reads[node] = self._read(node)
        return self._reads[node]

    def _read(self, node):
        from .partition import POINTWISE

        result, seen, emitted = [], set(), set()
        pending = [(node, tuple(range(len(node.shape))))]
        # Track projections, not a growing frontier copy at every DAG prefix.
        while pending:
            value, projection = pending.pop()
            state = (value, projection)
            if state in seen:
                continue
            seen.add(state)
            view = self.view(value)
            if view is not None:
                axes = tuple(CONSTANT_AXIS if axis is None else view.stride(axis) for axis in projection)
                key = (value, axes)
                if key not in emitted:
                    emitted.add(key)
                    result.append(ReadAccess(value, view, axes))
                continue
            if value.op in {'constant', 'arange'}:
                continue
            if value.op == 'transpose':
                axes = value.attr('axes')
                pending.append((value.args[0], tuple(None if axis is None else axes[axis] for axis in projection)))
                continue
            if value.op == 'reshape':
                parent = value.args[0]
                before = [(i, size) for i, size in enumerate(parent.shape) if size != 1]
                after = [(i, size) for i, size in enumerate(value.shape) if size != 1]
                if [size for _, size in before] != [size for _, size in after]:
                    return None
                mapping = {new: old for (old, _), (new, _) in zip(before, after)}
                pending.append((parent, tuple(mapping.get(axis) for axis in projection)))
                continue
            if value.op not in POINTWISE or value.op == 'after':
                return None
            for arg in reversed(value.args):
                leading = len(value.shape) - len(arg.shape)
                if leading < 0:
                    return None
                axes = tuple(None if axis is None or axis < leading or arg.shape[axis-leading] == 1
                             else axis-leading for axis in projection)
                pending.append((arg, axes))
        return tuple(result)


def input_views(node, *, full_shape=False):
    """Unique read frontiers in stable argument order; unknown stays unknown."""
    reads = AccessAnalysis().reads(node)
    if reads is None:
        return None
    return tuple(dict.fromkeys(read.node for read in reads
                               if not full_shape or read.node.shape == node.shape))


def contiguous_axis_requirements(reads, axis):
    """Descriptor equalities sufficient for contiguous or static splat reads.

    Return None for an unproved/impossible axis and () for static splats.
    Element strides stay live; this makes no pointer-alignment assertion.
    Compare descriptors directly, avoiding overflow in multiplied strides.
    """
    if reads is None:
        return None
    requirements = {}
    for read in reads:
        increment = read.axes[axis]
        if increment.constant:
            continue
        if increment.multiplier not in (-1, 1):
            return None
        key = read.view.leaf, increment.input_axis
        expected = increment.multiplier
        if key in requirements and requirements[key] != expected:
            return None
        requirements[key] = expected
    return tuple((leaf, dimension, expected)
                 for (leaf, dimension), expected in requirements.items())


def bounded_axis_requirements(reads, axis, limit):
    """Descriptor intervals proving a bounded absolute element increment.

    Divide the bound by the affine multiplier at compile time, so a runtime
    stride product or abs(INT64_MIN) cannot overflow while evaluating a guard.
    This proves address geometry, not that gathering is faster than packing.
    """
    if type(limit) is not int or not 1 <= limit < 1 << 63:
        raise ValueError('stride bound must be a positive signed-i64 integer')
    if reads is None:
        return None
    requirements = {}
    for read in reads:
        increment = read.axes[axis]
        if increment.constant:
            continue
        key = read.view.leaf, increment.input_axis
        bound = limit // abs(increment.multiplier)
        requirements[key] = min(requirements.get(key, bound), bound)
    return tuple((leaf, dimension, -bound, bound)
                 for (leaf, dimension), bound in requirements.items())
