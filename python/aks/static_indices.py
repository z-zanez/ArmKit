"""Range proofs for checked, statically generated integer indices."""

from .grid_intervals import Bounds, domain, evaluate
from .reference_ranges import interval


_VIEWS = {'reshape', 'transpose', 'broadcast_to', 'index'}
_ARITHMETIC = {'add', 'sub', 'mul', 'floor_div', 'modulo'}
_COMPARISONS = {'lt', 'le', 'gt', 'ge'}
_TOTAL = _VIEWS | _ARITHMETIC | _COMPARISONS | {
    'constant', 'arange', 'select', 'logical_and', 'logical_or', 'eq', 'ne'}

_POSITION_PRODUCERS = {'order_indices', 'argmax', 'argmin'}
_PURE_SCORE_OPS = _VIEWS | {'input', 'constant', 'arange', 'cast', 'add', 'sub', 'mul',
    'div', 'exp', 'max', 'min', 'sum', 'matmul', 'batched_matmul'}


def bounded_positions(index, length):
    """Ordering returns positions in the entire source axis, even for a small top-k."""
    while index.op in _VIEWS:
        index = index.args[0]
    if index.op not in _POSITION_PRODUCERS:
        return False
    scores = index.args[0]
    extent = scores.shape[index.attr('axis')]
    if type(extent) is not int or not 0 < extent <= min(length, 2**31 - 1):
        return False
    # Removing an eager validation traversal must not suppress observable effects
    # in the indices, including when the consuming output has no elements.
    seen, pending = set(), [scores]
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        if node.op not in _PURE_SCORE_OPS or len(seen) >= 128:
            return False
        seen.add(node)
        pending.extend(node.args)
    return True


def _coordinate_facts(facts, span):
    """Propagate masked row/column bounds back to a logical linear index."""
    coordinates = {}
    for term, bounds in tuple(facts.items()):
        if term.op in {'add', 'sub'}:
            value, offset = term.args
            if offset.op != 'constant' or offset.shape:
                continue
            original = span(value)
            delta = offset.attr('value') * (1 if term.op == 'add' else -1)
            limits = domain(term.dtype)
            if (original is None or limits is None or original.low + delta < limits.low
                    or original.high + delta > limits.high):
                continue
            term = value
            bounds = Bounds(bounds.low - delta, bounds.high - delta)
        if term.op not in {'floor_div', 'modulo'}:
            continue
        value, divisor = term.args
        if divisor.op != 'constant' or divisor.shape or divisor.attr('value') <= 0:
            continue
        parts = coordinates.setdefault((value, divisor.attr('value')), {})
        parts[term.op] = bounds
    for (value, divisor), parts in coordinates.items():
        original = facts.get(value) or span(value)
        if original is None:
            continue
        quotient = parts.get('floor_div', Bounds(original.low // divisor, original.high // divisor))
        remainder = parts.get('modulo', Bounds(0, divisor - 1))
        # x = (x // d) * d + (x % d), with the proof evaluated in Python integers.
        low = max(original.low, quotient.low * divisor + remainder.low)
        high = min(original.high, quotient.high * divisor + remainder.high)
        if low <= high:
            facts[value] = Bounds(low, high)


def in_bounds(index, length):
    if type(length) is not int or length <= 0:
        return False
    if bounded_positions(index, length):
        return True
    seen, pending = set(), [index]
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        if (node.op not in _TOTAL or len(seen) >= 128
                or any(type(d) is not int for d in node.shape)):
            return False
        if (node.op in {'floor_div', 'modulo'} and
                (node.args[1].op != 'constant' or node.args[1].attr('value') <= 0)):
            return False
        seen.add(node)
        pending.extend(node.args)

    memo = {}
    def span(node):
        return interval(node, memo, {})

    def fits(bounds):
        return bounds is not None and 0 <= bounds.low and bounds.high < length

    if fits(span(index)):
        return True
    while index.op in _VIEWS:
        index = index.args[0]
    if index.op != 'select' or not fits(span(index.args[2])):
        return False

    # A mask and its selected value can spell the same coordinate in two
    # separate source expressions. Share precise typed expressions before
    # propagating a mask fact to the matching value.
    from .ir import Kernel
    from .transforms import _common_subexpressions
    index = _common_subexpressions(Kernel('index_bounds', index)).outputs[0]
    facts = {}
    pending = [index.args[0]]
    seen.clear()
    while pending:
        test = pending.pop()
        if test in seen:
            continue
        seen.add(test)
        if test.op == 'logical_and':
            pending.extend(test.args)
        elif test.op in _COMPARISONS:
            value, bound = test.args
            if bound.op != 'constant' or bound.shape:
                continue
            current = facts.get(value) or span(value)
            if current is None:
                continue
            limit = bound.attr('value')
            lo, hi = current.low, current.high
            if test.op in {'lt', 'le'}:
                hi = min(hi, limit - (test.op == 'lt'))
            else:
                lo = max(lo, limit + (test.op == 'gt'))
            if lo > hi:
                return True  # The condition cannot hold in any lane.
            facts[value] = Bounds(lo, hi)

    _coordinate_facts(facts, span)

    def when_true(node):
        if node not in facts:
            # An index or reshape in this branch can read a different predicate lane.
            # Use unconditional bounds across every such coordinate change.
            if node.op in _ARITHMETIC:
                args = [when_true(a) for a in node.args]
                facts[node] = evaluate(node, args) if all(b is not None for b in args) else None
            elif node.op == 'select' and node.args[0] in seen:
                facts[node] = when_true(node.args[1])
            else:
                facts[node] = span(node)
        return facts[node]

    return fits(when_true(index.args[1]))
