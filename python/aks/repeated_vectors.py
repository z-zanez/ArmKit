"""Retain pure broadcast factors reused across pointwise or reduction domains."""
import math

from .reduction_reuse import full_demand


_OPS = frozenset({'add', 'sub', 'mul', 'div', 'sqrt', 'abs', 'fma',
    'lt', 'le', 'gt', 'ge', 'eq', 'ne', 'select', 'logical_and',
    'logical_or', 'logical_not', 'logical_xor', 'reshape', 'broadcast_to'})
_FRONTIERS = frozenset({'sum', 'min', 'max', 'input', 'constant'})
_TRANSCENDENTALS = frozenset({'exp', 'log', 'tanh', 'sin', 'cos'})


def candidates(nodes, materialized, lanes):
    demand = full_demand(nodes)
    boundaries = set(materialized) | {n for n in nodes if n.op in _FRONTIERS}
    selected, blocked = [], set()
    remaining = 16 * lanes * 4

    def dependency_cost(node, seen, *, include_math=False):
        if node in seen or node in boundaries:
            return 0
        seen.add(node)
        if node.op == 'index' and node.args[0] in boundaries:
            return 0
        if node.op not in _OPS and not (include_math and node.op in _TRANSCENDENTALS):
            return None
        children = [dependency_cost(arg, seen, include_math=include_math) for arg in node.args]
        if any(value is None for value in children):
            return None
        weight = (16 if node.op in _TRANSCENDENTALS else
                  4 if node.op in {'sqrt', 'div'} else int(node.op not in {'reshape', 'broadcast_to'}))
        return weight + sum(children)

    for node in reversed(nodes):
        count = math.prod(node.shape)
        if (node in blocked or node in boundaries or node.dtype.value != 'f32'
                or not node.shape or any(d != 1 for d in node.shape[:-1])
                or not 1 < count <= 4 * lanes or demand[node] is None
                or demand[node] < 4 * count):
            continue
        dependencies = set()
        cost = dependency_cost(node, dependencies)
        size = ((4 * count + 63) // 64) * 64
        reuse = demand[node] // count
        # Charge the retained store and repeated loads against arithmetic
        # removed from the larger consumer domain, rather than counting only
        # the expression's size at one coordinate.
        if cost is None or (reuse - 1) * cost <= 2 * (reuse + 1) or size > remaining:
            continue
        selected.append(node)
        blocked.update(dependencies)
        remaining -= size
    # A broadcast factor in an eager pointwise reduction is read for every
    # output row. Keep an expensive factor in its smaller producer domain.
    # Bound its allocation by the size of the reduction output already required.
    if any(n.op in {'assertion', 'conditional_result', 'loop_result', 'while_result'}
           or n.op.startswith('memory_') for n in nodes):
        return frozenset(selected)
    for reduction in nodes:
        if reduction.op not in {'sum', 'min', 'max'}:
            continue
        term = reduction.args[0]
        if (term.op not in {'add', 'sub', 'mul', 'div', 'fma'} or not term.shape
                or reduction.attr('axis') != len(term.shape) - 1 or not math.prod(term.shape)):
            continue
        remaining_values = math.prod(reduction.shape)
        for factor in term.args:
            count = math.prod(factor.shape)
            if (factor.dtype.value != 'f32' or factor in boundaries or factor in blocked
                    or not factor.shape or factor.shape[-1] != term.shape[-1]
                    or not 1 < count <= remaining_values):
                continue
            reuse = math.prod(term.shape) // count
            dependencies = set()
            cost = dependency_cost(factor, dependencies, include_math=True)
            if (reuse < 4 or cost is None or (reuse - 1) * cost <= 2 * (reuse + 1)
                    or not any(n.op in _TRANSCENDENTALS for n in dependencies)):
                continue
            selected.append(factor)
            blocked.update(dependencies)
            remaining_values -= count
    return frozenset(selected)
