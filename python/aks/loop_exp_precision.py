"""Refine explicitly approximate exponentials from local bounds and feedback uses."""
from dataclasses import replace
from .grid_intervals import Bounds, evaluate, compared_extremum


def _value(node):
    while node.op == 'after':
        node = node.args[1]
    return node


def _trips(node):
    values = {}
    root = _value(node)
    stack = [(root, False)]
    while stack:
        current, ready = stack.pop()
        if current in values:
            continue
        if current.op == 'axis_extent':
            size = current.args[0].shape[current.attr('axis')]
            values[current] = Bounds(size, size) if type(size) is int else None
        elif current.op in ('constant', 'add', 'sub', 'mul', 'floor_div'):
            args = tuple(_value(arg) for arg in current.args)
            if ready:
                values[current] = evaluate(current, [values[arg] for arg in args])
            else:
                stack.append((current, True))
                stack.extend((arg, False) for arg in args if arg not in values)
        else:
            values[current] = None
    return values[root]


def _feedback_factors(output, state):
    """Collect factors that multiply the previous value of this same output."""
    pending = [output]
    seen = set()
    factors = set()
    while pending:
        node = _value(pending.pop())
        if node in seen:
            continue
        seen.add(node)
        if node.op in ('add', 'sub'):
            pending.extend(node.args)
        elif node.op == 'mul':
            left, right = map(_value, node.args)
            if left is state:
                factors.add(right)
            if right is state:
                factors.add(left)
    return factors


def refine(region, iterations, states):
    """Keep a bounded difference explicit, spending precision on feedback scales."""
    from .ir import Kernel
    candidates = [node for node in region.nodes if node.op == 'exp'
                  and dict(node.attrs).get('approximation') == 'nonpositive-table']
    if not candidates:
        return region
    trips = _trips(iterations)
    if trips is None or trips.low < 2:
        return region
    feedback = set()
    for state, output in zip(states, region.outputs):
        feedback.update(_feedback_factors(output, state))
    changes = {}
    for node in candidates:
        argument = _value(node.args[0])
        if argument.op != 'sub':
            continue
        value, bound = map(_value, argument.args)
        bounds = (tuple(map(_value, bound.args[1:]))
                  if compared_extremum(bound) is max else (bound,))
        if node in feedback and any(value is term for term in bounds):
            changes[node] = (('approximation', 'nonpositive-linear'),)
        elif any(term.op == 'max' and _value(term.args[0]) is value
                 and (term.attr('keepdims') or term.attr('axis') == 0) for term in bounds):
            changes[node] = (('approximation', 'nonpositive-table'), ('direct_difference', True))
    if not changes:
        return region
    mapped = {}
    for node in region.nodes:
        args = tuple(mapped[arg] for arg in node.args)
        mapped[node] = (replace(node, args=args, attrs=changes.get(node, node.attrs))
                        if node in changes or args != node.args else node)
    return Kernel(region.name, tuple(mapped[x] for x in region.outputs), locations=region.locations)
