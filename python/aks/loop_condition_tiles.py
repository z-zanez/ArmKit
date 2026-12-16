"""Distribute proven exact state extrema over existing loop column tiles."""
import math

from .grid_intervals import Bounds
from .reference_ranges import interval


_EXACT = 2**24


def _integral_float(node, bindings, memo):
    if node in memo:
        return memo[node]
    memo[node] = None
    result = bindings.get(node)
    if result is not None:
        memo[node] = result
        return result
    if node.dtype.value != 'f32':
        return None
    if node.op == 'constant':
        value = float(node.attr('value'))
        if math.isfinite(value) and value.is_integer() and math.copysign(1., value) > 0:
            result = Bounds(int(value), int(value))
    elif node.op == 'cast' and node.args[0].dtype.value in {'bool', 'i8', 'u8', 'i32'}:
        result = (Bounds(0, 1) if node.args[0].dtype.value == 'bool'
                  else interval(node.args[0], {}))
    elif node.op in {'reshape', 'transpose', 'broadcast_to', 'index', 'select', 'add', 'mul'}:
        arguments = node.args[1:] if node.op == 'select' else node.args
        spans = [_integral_float(arg, bindings, memo) for arg in arguments]
        if all(span is not None for span in spans):
            a = spans[0]
            if node.op == 'add':
                b = spans[1]
                result = Bounds(a.low+b.low, a.high+b.high)
            elif node.op == 'mul':
                b = spans[1]
                result = Bounds(a.low*b.low, a.high*b.high)
            elif node.op == 'select':
                b = spans[1]
                result = Bounds(min(a.low,b.low), max(a.high,b.high))
            else:
                result = a
    if result is not None and not 0 <= result.low <= result.high <= _EXACT:
        result = None
    memo[node] = result
    return result


def integral_states(region, initial, limit=_EXACT):
    """Prove a closed, nonnegative exact-integer, positive-zero domain.

    Binding each candidate to the full domain prevents accepting a recurrence
    merely because its first update is safe, such as repeatedly doubling one.
    """
    def inside(node, bindings):
        span = _integral_float(node, bindings, {})
        return span is not None and span.high <= limit
    safe = {i for i, node in enumerate(initial)
            if len(node.shape) == 1 and inside(node, {})}
    parameters = {int(p.attr('name')[6:]): p for p in region.inputs
                  if p.attr('name').startswith('state_')}
    while safe:
        bindings = {parameters[i]: Bounds(0, limit) for i in safe if i in parameters}
        closed = {i for i in safe if inside(region.outputs[i], bindings)}
        if closed == safe:
            break
        safe = closed
    return safe


def extrema(condition, region, initial):
    safe = integral_states(region, initial)
    selected = {}
    for node in condition.nodes:
        if node.op not in {'min', 'max'} or node.attr('axis') != 0:
            continue
        source = node.args[0]
        if (source.op != 'input' or len(source.shape) != 1
                or not source.attr('name').startswith('state_')):
            continue
        index = int(source.attr('name')[6:])
        if source.dtype.value == 'i32' or index in safe:
            selected[node] = index
    return selected


def predicate_condition(condition, region, initial):
    from dataclasses import replace
    from .ir import Kernel
    safe = integral_states(region, initial, 1)
    if not safe:
        return condition
    mapping = {}
    changed = False
    for node in condition.nodes:
        source = node.args[0] if node.op in {'min', 'max'} else None
        if (source is not None and source.op == 'input' and len(source.shape) == 1
                and source.shape[0] > 0 and source.attr('name').startswith('state_')
                and int(source.attr('name')[6:]) in safe):
            value = (source > 0).cast(source.dtype)
            mapping[node] = replace(node, args=(value,))
            changed = True
        else:
            mapping[node] = replace(node, args=tuple(mapping[a] for a in node.args))
    return Kernel(condition.name, tuple(mapping[n] for n in condition.outputs)) if changed else condition
