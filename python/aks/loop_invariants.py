"""Reuse pure loop invariants lazily, with bounded costly pointwise caches."""

import math

from .integer import INTEGER_OPS


_PURE = frozenset({
    'constant', 'arange', 'add', 'sub', 'mul', 'div', 'lt', 'gt', 'le', 'ge',
    'eq', 'ne', 'cast', 'select', 'logical_and', 'logical_or', 'logical_xor',
    'logical_not', 'exp', 'log', 'pow', 'sqrt', 'tanh', 'sin', 'cos', 'floor', 'ceil', 'trunc', 'round_even', 'abs', 'maximum', 'minimum',
    'reshape', 'transpose', 'broadcast_to', 'sum', 'max', 'min', 'argmax',
    'argmin', 'cumsum',
}) | INTEGER_OPS


def invariant_values(nodes, leaders, moving):
    """Only private captures, passthrough state and total pure expressions qualify."""
    invariant = set()
    for node in nodes:
        if node.op == 'input':
            name = node.attr('name')
            stable = name.startswith('capture_') or (
                name.startswith('state_') and leaders[int(name[6:])] not in moving)
        else:
            stable = node.op in _PURE and all(arg in invariant for arg in node.args)
            if node.op == 'div' and not node.dtype.floating:
                stable = False
        if stable:
            invariant.add(node)
    return frozenset(invariant)


def invariant_materializations(nodes, leaders, moving, candidates):
    """Guard eligible materializations without speculating across effects."""
    invariant = invariant_values(nodes, leaders, moving)
    return frozenset(node for node in candidates if node in invariant and node.args
                     and math.prod(node.args[0].shape) > 1)


def pointwise_candidates(nodes, leaders, moving, materialized, *, max_trips=None):
    """Bound costly full-demand caches by the existing invariant snapshot bytes."""
    from .reduction_reuse import full_demand

    if max_trips is not None and max_trips <= 1:
        return frozenset()
    invariant = invariant_values(nodes, leaders, moving)
    demand = full_demand(nodes)
    # A guarded power branch may have no active lanes. Do not turn that
    # skipped work into an eager first-iteration cache fill.
    power_demand = full_demand(nodes, barriers={'select'}) if any(n.op == 'pow' for n in nodes) else {}
    snapshots = {}
    for node in nodes:
        if node.op == 'input' and node in invariant and node in materialized:
            base, storage = materialized[node]
            size = math.prod(node.shape) * (8 if storage == 'f64' else 4)
            snapshots[base] = max(snapshots.get(base, 0), (size + 63) // 64 * 64)
    remaining = sum(snapshots.values())
    selected = set()
    # Prefer downstream costly results when nested functions share a snapshot.
    for node in reversed(nodes):
        if node.op not in {'exp', 'log', 'tanh', 'sin', 'cos', 'pow'} or node not in invariant or demand[node] is None:
            continue
        if (node.op == 'pow' and node.args[1].op == 'constant'
                and node.args[1].attr('value') in {0, 1, 2}):
            continue
        if node.op == 'pow' and power_demand[node] is None:
            continue
        count = math.prod(node.shape)
        size = (count * (8 if node.dtype.value == 'f64' else 4) + 63) // 64 * 64
        if count > 1 and size <= remaining:
            selected.add(node)
            remaining -= size
    return frozenset(selected)
