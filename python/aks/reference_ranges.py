"""Scoped integer facts for executable masks, preserving source memory proofs."""
from functools import wraps

from .grid_intervals import Bounds, evaluate


def interval(node, memo, bindings=None, *, effect_values=False, completed=None):
    """Bound pure integer expressions; capture facts may follow evaluated effects."""
    if node in memo:
        return memo[node]
    if len(memo) >= 128:
        return None
    memo[node] = None
    if node.dtype.value not in {'bool', 'i32', 'i8', 'u8'}:
        return None
    if bindings and node in bindings:
        result = bindings[node]
    elif node.op == 'axis_extent':
        size = node.args[0].shape[node.attr('axis')]
        result = Bounds(size, size) if type(size) is int and 0 <= size <= 2147483647 else None
    elif node.op == 'axis_indices':
        size = node.shape[0]
        result = Bounds(0, size-1) if type(size) is int and 0 < size <= 2147483647 else None
    elif node.op == 'after' and (effect_values or completed is not None and completed(node.args[0])):
        result = interval(node.args[1], memo, bindings, effect_values=effect_values, completed=completed)
    elif (bindings is not None or effect_values) and node.op in {'floor_div','modulo','select'}:
        spans = [interval(arg,memo,bindings,effect_values=effect_values,completed=completed)
                 for arg in node.args]
        result = None
        if all(span is not None for span in spans):
            if node.op == 'select':
                result = evaluate(node,spans)
            else:
                numerator,divisor = spans
                if (not divisor.low <= 0 <= divisor.high and
                        not (numerator.low == -2**31 and divisor.low <= -1 <= divisor.high)):
                    result = evaluate(node,spans)
    elif node.op in {'constant', 'arange', 'reshape', 'transpose', 'broadcast_to',
                     'index', 'cast', 'add', 'sub', 'mul', 'lt', 'le', 'gt', 'ge',
                     'eq', 'ne', 'logical_and', 'logical_or', 'logical_xor', 'logical_not'}:
        spans = [interval(arg,memo,bindings,effect_values=effect_values,completed=completed)
                 for arg in node.args]
        result = evaluate(node, spans) if all(span is not None for span in spans) else None
    else:
        result = None
    memo[node] = result
    return result


def executable_mask(mask, bindings, *, completed=None):
    """Simplify a total mask without rewriting its original proof expression."""
    if not bindings:
        return mask
    from .ir import as_tensor
    memo, changed = {}, {}
    def visit(node):
        if node in changed:
            return changed[node]
        if len(changed) >= 128:
            return node
        span = interval(node, memo, bindings, completed=completed)
        result = node
        if span is not None and span.low == span.high:
            result = as_tensor(bool(span.low), 'bool')
        elif node.op == 'logical_and':
            left, right = (visit(arg) for arg in node.args)
            if left.op == 'constant' and left.attr('value') is True:
                result = right
            elif right.op == 'constant' and right.attr('value') is True:
                result = left
            elif left is not node.args[0] or right is not node.args[1]:
                result = left & right
        elif node.op == 'after' and completed is not None and completed(node.args[0]):
            value = visit(node.args[1])
            if value is not node.args[1]:
                result = value
        elif node.op == 'broadcast_to':
            value = visit(node.args[0])
            if value is not node.args[0]:
                result = value.broadcast_to(node.shape)
        changed[node] = result
        return result
    return visit(mask)


def scoped(function):
    """Bind immutable captures and counted-loop induction, never evolving state."""
    @wraps(function)
    def lower(driver, node):
        # Mixed SME regions use these facts only for private contiguous reads.
        field = ('private_read_ranges' if getattr(driver, 'matrix_schedule', None) is not None
                 else 'reference_ranges')
        from .control_flow import regions
        previous = getattr(driver, field, {})
        if node.op == 'loop_result':
            graphs = (driver.loop_body(node),)
            count = node.attr('state_count')
            captured = node.args[count+1:]
            trips = interval(node.args[0], {}, previous, effect_values=True)
        elif node.op == 'conditional_result':
            graphs = tuple(graph for _, graph in regions(node))
            captured, trips = node.args[1:], None
        else:
            graphs = tuple(graph for _, graph in regions(node))
            captured, trips = node.args[node.attr('state_count'):], None
        bindings = dict(previous)
        for graph in graphs:
            for parameter in graph.inputs:
                bindings.pop(parameter, None)
                name = parameter.attr('name')
                span = None
                if name.startswith('capture_'):
                    source = captured[int(name.split('_')[-1])]
                    span = interval(source, {}, previous, effect_values=True)
                elif name == 'iteration' and trips is not None and 0 < trips.high < 2**31:
                    span = Bounds(0, trips.high-1)
                if span is not None:
                    bindings[parameter] = span
        setattr(driver, field, bindings)
        try:
            return function(driver, node)
        finally:
            setattr(driver, field, previous)
    return lower
