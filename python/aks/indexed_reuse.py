"""Bound repeated expression expansion across pure indexing boundaries."""

from collections import defaultdict
from math import prod

from .partition import POINTWISE


_VIEWS = frozenset({'reshape', 'transpose', 'broadcast_to', 'index'})
_LEAVES = frozenset({'input', 'constant', 'constant_table', 'arange'})
_REINDEX = frozenset({'take', 'gather', 'index', 'transpose', 'reshape'})
_PURE = (POINTWISE - {'after'}) | _VIEWS | _LEAVES | {'take', 'gather'}


def merged_indexed_values(nodes, lanes):
    """Keep merged-row indexed producers in vectorizable source coordinates."""
    nodes = tuple(nodes)
    def bound(token):
        # Inputs are already bound on region entry. Never cross a local write,
        # assertion or control result merely to discover a retained value.
        if token.op in {'input', 'constant', 'memory_anchor'}:
            return True
        if token.op == 'memory_token':
            return bound(token.args[0])
        return token.op == 'after' and all(bound(a) for a in token.args)

    def unorder(node):
        while node.op == 'after' and bound(node.args[0]):
            node = node.args[1]
        return node

    views = {unorder(n.args[0]) for n in nodes if n.op in {'gather', 'scatter'}}
    views.update(unorder(n.args[2]) for n in nodes if n.op == 'scatter')
    # Retain the ordered node itself at its existing materialization point.
    # Scatter donation still checks actual storage and unfinished old reads.
    return frozenset(n.args[0] for n in nodes if n.op == 'reshape' and n in views
        and n.shape and n.args[0].shape and n.shape[-1] > n.args[0].shape[-1]
        and prod(n.shape) >= lanes and n.dtype.value in {'f32', 'i32'}
        and unorder(n.args[0]).op in {'add', 'sub', 'mul', 'div', 'select', 'fma'})


def indexed_update_values(nodes, lanes):
    """Snapshot small updates before donating a much larger private state."""
    from .scatter_updates import unview
    nodes = tuple(nodes)
    retained = set(merged_indexed_values(nodes, lanes))
    if any(node.op not in _PURE | {'scatter'} for node in nodes):
        return frozenset(retained)
    for node in nodes:
        if node.op != 'scatter':
            continue
        source, values = unview(node.args[0]), node.args[2]
        if (source.op != 'input' or not source.attr('name').startswith('state_')
                or values.dtype.value not in {'f32', 'f64', 'i32'}
                or not lanes <= prod(values.shape) <= prod(source.shape) // 4):
            continue
        pending, seen = [values], set()
        while pending:
            value = pending.pop()
            if value in seen:
                continue
            seen.add(value)
            pending.extend(value.args)
        if any(n.op == 'input' and n.attr('name').startswith('state_') for n in seen):
            retained.add(values)
    return frozenset(retained)


def reused_indexed_values(nodes):
    """Retain costly shared producers read at distinct logical coordinates.

    The scope must be pure: no reference effects, assertions or control regions
    are moved. Index operations remain bounds-protected by ordinary lowering.
    Counts bound expression expansion, not cycles or physical memory traffic.
    """
    nodes = tuple(nodes)
    if any(n.op not in _PURE for n in nodes):
        return frozenset()
    users, indexed = defaultdict(set), set()
    for node in nodes:
        for arg in node.args:
            users[arg].add(node)
        if node.op in _REINDEX:
            indexed.add(node.args[0])
    demand = defaultdict(int)
    for node in reversed(nodes):
        if not users[node]:
            demand[node] += prod(node.shape)
        for arg in set(node.args):
            demand[arg] = min((1 << 62), demand[arg] + demand[node])
    footprints, weights, selected, storage = {}, {}, set(), 0
    for node in nodes:
        # Share a DAG within one coordinate; an indexing boundary starts a
        # separate evaluation scope whose internal work is charged once.
        footprint = frozenset((node,)).union(*(footprints[arg] for arg in node.args))
        weights[node] = 1
        cost = min(sum(weights[item] for item in footprint), 1 << 20)
        size = prod(node.shape)
        allocation = ((size * (8 if node.dtype.value == 'f64' else 4) + 63) // 64) * 64
        if (node in indexed and len(users[node]) > 1 and cost >= 32 and size
                and demand[node] >= size
                and node.op not in _VIEWS | _LEAVES
                and storage + allocation <= 8 * 1024 * 1024):
            selected.add(node)
            storage += allocation
            footprint = frozenset((node,))
        elif node.op in _REINDEX:
            weights[node] = cost
            footprint = frozenset((node,))
        footprints[node] = footprint
    return frozenset(selected)
