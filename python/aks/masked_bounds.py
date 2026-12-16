"""Prove reference index bounds from active-lane integer predicates."""
from .grid_intervals import Bounds, domain, evaluate


def prefix_mask(mask, axis, analysis):
    """Prove true lanes precede false lanes, without signed-wrap assumptions."""
    memo = {}

    def monotone(node, selected):
        step = analysis.increment(node, selected)
        if step == 0:
            return 0
        if step is None or node.dtype.value != 'i32':
            return None
        span = analysis._value_range(node)
        if span is not None and span.high-span.low < (1 << 32)-abs(step):
            return step
        return None

    def visit(node, selected):
        key = node, selected
        if key in memo:
            return memo[key]
        if len(memo) >= 128:
            return False
        memo[key] = False
        span = analysis._value_range(node)
        if analysis.increment(node, selected) == 0 or span is not None and span.low == span.high:
            result = True
        elif node.op in {'logical_and', 'logical_or'}:
            result = all(visit(arg, selected-len(node.shape)+len(arg.shape)) for arg in node.args)
        elif node.op == 'broadcast_to':
            arg = node.args[0]
            result = visit(arg, selected-len(node.shape)+len(arg.shape))
        elif node.op == 'after':
            result = visit(node.args[1], selected)
        elif node.op == 'transpose':
            result = visit(node.args[0], node.attr('axes')[selected]) if selected >= 0 else False
        elif node.op in {'lt', 'le', 'gt', 'ge'}:
            steps = [monotone(arg, selected-len(node.shape)+len(arg.shape)) for arg in node.args]
            if node.op in {'gt', 'ge'}:
                steps.reverse()
            result = None not in steps and steps[0] >= 0 and steps[1] <= 0
        else:
            result = False
        memo[key] = result
        return result

    return mask.dtype.value == 'bool' and visit(mask, axis)


def in_bounds(index, mask, count, *, bindings=None):
    """Only remove bounds checks, never descriptor checks or ordered effects.

    Constraints apply at the current broadcast coordinates. A view that changes
    those coordinates must use unconditional intervals instead. Integer overflow
    widens to the full type domain through the existing interval evaluator.
    """
    if type(count) is not int or not 0 < count <= 2147483647:
        return False
    bindings = {} if bindings is None else bindings
    for node, span in bindings.items():
        limit = domain(node.dtype)
        if (not isinstance(span, Bounds) or limit is None or
                not limit.low <= span.low <= span.high <= limit.high):
            return False
    constraints, plain, scoped, seen = {}, {}, {}, set()

    def interval(node, conditioned):
        memo = scoped if conditioned else plain
        if node in memo:
            return memo[node]
        if len(plain) + len(scoped) >= 256:
            return domain(node.dtype)
        if conditioned and node in constraints:
            result = constraints[node]
            if node in bindings:
                known = bindings[node]
                low, high = max(result.low, known.low), min(result.high, known.high)
                if low <= high:
                    result = Bounds(low, high)
        elif node in bindings:
            result = bindings[node]
        elif node.op == 'axis_extent' and type(node.args[0].shape[node.attr('axis')]) is int:
            value = node.args[0].shape[node.attr('axis')]
            result = Bounds(value, value) if 0 <= value <= 2147483647 else domain(node.dtype)
        elif node.op == 'axis_indices' and node.shape and type(node.shape[0]) is int:
            result = Bounds(0, max(0, node.shape[0]-1))
        elif node.op == 'after':
            result = interval(node.args[1], conditioned)
        else:
            keep_coordinates = node.op not in {'reshape', 'transpose', 'index'}
            args = [interval(arg, conditioned and keep_coordinates) for arg in node.args]
            result = evaluate(node, args)
        memo[node] = result
        return result

    pending = [mask]
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if len(seen) > 128:
            return False
        if node.op == 'logical_and':
            pending.extend(node.args)
        elif node.op == 'broadcast_to':
            pending.append(node.args[0])
        elif node.op == 'after':
            pending.append(node.args[1])
        elif node.op in {'lt', 'le', 'gt', 'ge', 'eq'}:
            left, right = node.args
            operation = node.op
            constant = interval(right, False)
            if constant is None or constant.low != constant.high:
                left, right = right, left
                operation = {'lt': 'gt', 'le': 'ge', 'gt': 'lt', 'ge': 'le', 'eq': 'eq'}[operation]
                constant = interval(right, False)
            if constant is None or constant.low != constant.high or left.dtype.value != 'i32':
                continue
            current = constraints.get(left, domain(left.dtype))
            low, high, value = current.low, current.high, constant.low
            if operation in {'gt', 'ge', 'eq'}:
                low = max(low, value + (operation == 'gt'))
            if operation in {'lt', 'le', 'eq'}:
                high = min(high, value - (operation == 'lt'))
            if low > high:
                return False
            constraints[left] = Bounds(low, high)
    result = interval(index, True)
    return result is not None and 0 <= result.low <= result.high < count
