"""Reuse costly full-demand expressions across materialization frontiers."""

import math

from .expression_work import expression_work
from .loop_invariants import _PURE


_COSTLY = frozenset({'exp', 'log', 'tanh', 'sin', 'cos'})
_FRONTIERS = frozenset({'sum', 'max', 'min', 'argmax', 'argmin', 'cumsum',
                        'matmul', 'batched_matmul'})
_SNAPSHOTS = frozenset({'input', 'constant', 'constant_table', 'arange',
                       'axis_indices', 'axis_extent', 'memory_read'})


def ordered_snapshots(nodes, materialized, evaluated=(), retained=()):
    """Track values after eager effects, without treating effects as pure.

    materialize_nodes emits memory operations and assertions in topological
    order. A dependency wrapper can expose a stable value only after its token
    has completed. Retained data is emitted at its first complete consumer,
    after that consumer's dependencies, never at the producer's syntax site.
    """
    from .source_memory import MEMORY_OPS

    snapshots = set(materialized) | set(retained)
    stable = snapshots | {n for n in nodes if n.op in _FRONTIERS}
    completed = set(materialized) | set(evaluated)
    for node in nodes:
        if node.op in MEMORY_OPS or node.op in _FRONTIERS or node.op in {'assertion', 'memory_anchor'}:
            completed.add(node)
        elif node.op == 'memory_token' and node.args[0] in completed:
            completed.add(node)
        private_read = False
        if node.op == 'gather' and all(a in stable for a in node.args[1:]):
            source = node.args[0]
            while source not in snapshots:
                if source.op == 'reshape':
                    source = source.args[0]
                elif source.op == 'after' and source.args[0] in completed:
                    source = source.args[1]
                else:
                    break
            private_read = source in snapshots
        private_index = node.op == 'index' and node.args[0] in snapshots
        if (node.op in _SNAPSHOTS or private_read or private_index
                or node.op in _PURE and all(a in stable for a in node.args)):
            stable.add(node)
        elif node.op == 'after' and node.args[0] in completed and node.args[1] in stable:
            stable.add(node)
            if node.args[1] in completed:
                completed.add(node)
    return frozenset(stable)


def full_demand(roots, boundaries, stable):
    seen, pending = set(), list(roots)
    while pending:
        node = pending.pop()
        if node in seen or node in boundaries or node not in stable:
            continue
        if node.op == 'after':
            operands = (node.args[1],)
        elif node.op in _PURE:
            operands = node.args
        else:
            continue
        seen.add(node)
        pending.extend(operands)
    return seen


def complete_group(group, retained=()):
    return all((n.op in _FRONTIERS or n in retained) and math.prod(n.shape)
               and all(math.prod(a.shape) for a in n.args) for n in group)


def shared_placements(nodes, groups, shared, materialized, evaluated=(), retained=()):
    """Initialize retained expressions at their first complete evaluation scan."""
    if not shared:
        return {}
    stable = ordered_snapshots(nodes, materialized, evaluated, retained)
    boundaries = set(materialized) | set(retained) | {n for n in nodes if n.op in _FRONTIERS}
    ready, placements = set(), {}
    for group in groups:
        if not complete_group(group, retained):
            continue
        roots = tuple(a for n in group for a in n.args)
        needed = full_demand(roots, boundaries | ready, stable) & shared
        if needed:
            placements[group[0]] = tuple(n for n in nodes if n in needed)
            ready.update(needed)
    if ready != set(shared):
        raise ValueError('retained expression has no complete consumer')
    return placements


def shared_expressions(nodes, materialized, *, exclude=(), groups=None, byte_limit=65536,
                       min_elements=2, evaluated=(), guarded_values=(), retained=()):
    """Select pure FP32 values demanded by separate complete evaluation scans.

    Partial indexing and unproven control/effect nodes stop demand. Existing snapshots
    and materialized frontiers are leaves, not opportunities to repeat their
    producers. The caller emits caches before their first complete consumer.
    """
    nodes = tuple(nodes)
    users = {node: set() for node in nodes}
    for node in nodes:
        for argument in node.args:
            if argument in users: users[argument].add(node)
    snapshots = set(materialized) | set(retained)
    boundaries = snapshots | {n for n in nodes if n.op in _FRONTIERS}
    stable = ordered_snapshots(nodes, materialized, evaluated, retained)

    if groups is None:
        from .sve_reduction_group import reduction_groups
        groups = reduction_groups(nodes, snapshots, exclude)
    regions = [tuple(a for node in group for a in node.args) for group in groups
               if complete_group(group, retained)]
    regions.append(tuple(node for node in nodes if not users[node]))
    demands = [full_demand(roots, boundaries, stable) for roots in regions]
    # A single-use map immediately followed by a mask can share the masked
    # value at the same footprint, including with consumers that pack it.
    def single_use_map(value, consumer):
        while value in stable and users.get(value) == {consumer}:
            if value.op in _COSTLY:
                return True
            if value.op != 'after' or value in boundaries:
                break
            consumer, value = value, value.args[1]
        return False

    masked = {node for node in nodes if node.op == 'select'
              and any(child.shape == node.shape and single_use_map(child, node)
                      for child in node.args[1:])}
    candidates = [node for node in reversed(nodes)
                  if (node.op in _COSTLY or node in guarded_values or node in masked) and node.dtype.value == 'f32'
                  and node not in boundaries and node not in exclude
                  and math.prod(node.shape) >= max(2, min_elements)
                  and sum(node in d for d in demands) > 1]
    # Keep the work analysis inside the same proven full-demand regions.
    edges = {n: (n.args[1],) for n in nodes if n.op == 'after' and n in stable}
    leaves = {n for n in nodes if (n.op not in _PURE and n not in edges) or n not in stable}
    selected, remaining = [], byte_limit
    for node in candidates:
        size = (math.prod(node.shape) * 4 + 63) // 64 * 64
        if size > remaining: continue
        trial = (*selected, node)
        work = expression_work(regions, trial, boundaries=boundaries, leaves=leaves, edges=edges)
        if not all(work.reloads[value] for value in trial): continue
        selected.append(node)
        remaining -= size
    # Preserve the established plan and admit additional caches by their live
    # footprint. A scan consuming one value while producing another needs both.
    from .consumer_materialization import consumer_groups
    terminal = regions[-1]
    for node in candidates:
        if node in selected or math.prod(node.shape) * 4 > byte_limit:
            continue
        trial = (*selected, node)
        ordered = consumer_groups(groups, frozenset(trial), snapshots, once=exclude)
        scans = [tuple(a for n in group for a in n.args) for group in ordered
                 if complete_group(group, retained)]
        scans.append(terminal)
        work = expression_work(scans, trial, boundaries=boundaries, leaves=leaves, edges=edges)
        if not all(work.reloads[value] for value in trial):
            continue
        events = {}
        for value, (first, last) in work.lifetimes.items():
            size = (math.prod(value.shape) * 4 + 63) // 64 * 64
            events[first] = events.get(first, 0) + size
            events[last + 1] = events.get(last + 1, 0) - size
        live, peak = 0, 0
        for scan in sorted(events):
            live += events[scan]
            peak = max(peak, live)
        if peak <= byte_limit:
            selected.append(node)
    return frozenset(selected)
