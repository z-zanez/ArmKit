"""Bound intermediate storage to a row while preserving ordered consumers."""

from contextlib import contextmanager
import math

from .lowering import Instruction
from .sve_row_schedule import row_reduction_groups
from .sve_row_fusion import row_fusion_shape


def expression_nodes(roots):
    seen = set()
    def visit(node):
        if node in seen or node.op in {'sum', 'min', 'max'}:
            return
        seen.add(node)
        for arg in node.args:
            visit(arg)
    for root in roots:
        visit(root)
    return seen


def cached_row_nodes(lowerer, *, cache_limit=2, byte_limit=65536, demand=None, peak=None, cost=None,
                     allow_reassociated=False, row_coordinates=None):
    shape = row_fusion_shape(lowerer.kernel)
    if shape is None or not math.prod(shape):
        return ()
    nodes = lowerer.kernel.nodes
    views = any(n.op in {'transpose', 'reshape', 'index'} for n in nodes)
    if (views and row_coordinates is None):
        return ()
    if any(not allow_reassociated and n.op == 'sum' and dict(n.attrs).get('order') == 'reassociated'
           for n in nodes):
        return ()
    consumers = [expression_nodes(tuple(n.args[0] for n in group))
                 for group in row_reduction_groups(lowerer)
                 if group[0].op in {'sum', 'min', 'max'}]
    consumers.append(expression_nodes(lowerer.kernel.outputs))
    candidates = [n for n in nodes if n.shape == shape and n.dtype.value == 'f32'
                  and (not views or n in row_coordinates)
                  and n.op in {'exp', 'log', 'tanh', 'sin', 'cos'} and sum(n in c for c in consumers) > 1]
    candidates.sort(key=lambda n: -sum(n in c for c in consumers))
    row_bytes = ((shape[-1] * 4 + 63) // 64) * 64
    limit = min(cache_limit, byte_limit // row_bytes)
    previous = tuple(candidates[:limit])
    automatic = demand is None
    if automatic:
        demand = bool(previous) and preferred_cached_rows(lowerer, previous)
    if not demand:
        return previous
    reads = cache_reload_counts(lowerer, candidates)
    useful = [node for node in candidates if reads[node]]
    useful.sort(key=lambda node: -reads[node])
    selected = tuple(useful[:limit])
    # Store-only pruning regresses on some native layouts. Prefer eliminating
    # repeated math by caching an expression absent from the preceding plan.
    if automatic and not any(node not in previous for node in selected):
        selected = previous
    if peak is None:
        peak = automatic and cache_limit == 2 and byte_limit == 65536
    if peak:
        selected = expand_cached_row_nodes(lowerer, selected)
    if cost is None:
        cost = automatic and peak
    if cost:
        from .sve_row_cost import cost_selected_row_nodes
        selected = cost_selected_row_nodes(lowerer, selected)
    return selected


def cache_reload_counts(lowerer, nodes):
    """Count full-scan reloads, stopping at already-produced cached values."""
    from .expression_work import expression_work
    consumers = [tuple(n.args[0] for n in group)
                 for group in row_reduction_groups(lowerer)
                 if group[0].op in {'sum', 'min', 'max'}]
    consumers.extend((node,) for node in lowerer.kernel.outputs)
    return expression_work(consumers, nodes,
        boundaries=(n for n in lowerer.kernel.nodes if n.op in {'sum', 'min', 'max'})).reloads


def expand_cached_row_nodes(lowerer, previous):
    """Add useful logical caches without increasing peak physical row storage."""
    if not previous or not preferred_cached_rows(lowerer, previous):
        return previous
    # Limit analysis as well as storage. The row schedule has at most eight
    # reductions; unusually large expression frontiers keep the old plan.
    candidates = cached_row_nodes(lowerer, cache_limit=17, byte_limit=1 << 30, demand=False)
    if len(candidates) > 16 or all(node in previous for node in candidates):
        return previous
    slots = len(set(row_cache_storage(lowerer, previous, enabled=True)))
    selected = tuple(previous)
    for node in candidates:
        if node in selected or len(selected) >= 8:
            continue
        trial = (*selected, node)
        if (len(set(row_cache_storage(lowerer, trial, enabled=True))) <= slots
                and all(cache_reload_counts(lowerer, trial).values())):
            selected = trial
    return selected


class RowCache:
    def __init__(self, lowerer, shape, nodes):
        self.lowerer = lowerer
        self.saved = lowerer.row_cache_values
        storage = {}
        self.slots = {}
        for node, slot in zip(nodes, row_cache_storage(lowerer, nodes)):
            if slot not in storage:
                storage[slot] = lowerer.reserve_workspace(shape[-1]*4, pinned=True)
            self.slots[node] = [storage[slot], False]

    def install(self):
        self.lowerer.row_cache_values = self.slots

    def restore(self):
        self.lowerer.row_cache_values = self.saved

    @contextmanager
    def consumer(self, roots):
        needed = expression_nodes(roots).intersection(self.slots)
        yield
        for node in needed:
            self.slots[node][1] = True


def row_cache_storage(lowerer, nodes, *, enabled=None):
    """Color full-scan lifetimes; touching scans must keep distinct storage."""
    separate = tuple(range(len(nodes)))
    if enabled is None:
        enabled = preferred_cached_rows(lowerer, nodes)
    if not enabled or len(nodes) < 2:
        return separate
    from .expression_work import expression_work
    consumers = [tuple(n.args[0] for n in group)
                 for group in row_reduction_groups(lowerer)
                 if group[0].op in {'sum', 'min', 'max'}]
    consumers.extend((node,) for node in lowerer.kernel.outputs)
    work = expression_work(consumers, nodes,
        boundaries=(n for n in lowerer.kernel.nodes if n.op in {'sum', 'min', 'max'}))
    lifetimes = []
    for index, node in enumerate(nodes):
        lifetime = work.lifetimes.get(node)
        if lifetime is None:
            return separate
        lifetimes.append((*lifetime, index))
    ends, slots = [], list(separate)
    for first, last, index in sorted(lifetimes):
        available = next((slot for slot, end in enumerate(ends) if end < first), len(ends))
        if available == len(ends):
            ends.append(last)
        else:
            ends[available] = last
        slots[index] = available
    # Preserve allocation order and generated code if no storage is saved.
    return tuple(slots) if len(ends) < len(nodes) else separate


def cached_vector(lowerer, node, indices, axis, predicate, body, cache):
    slot = lowerer.row_cache_values[node]
    key = ('row-workspace', lowerer.group_key(node, indices, axis))
    if key in cache:
        return cache[key]
    offset = lowerer.binary(body, 'add', lowerer.workspace_base(body, slot[0], unit=4), indices[-1])
    if slot[1]:
        value = lowerer.emit(body, 'arm_workspace_load', 'vf32', predicate, offset, splat=axis < 0)
    else:
        # Evaluate through ordinary lowering (including grouped-math substitutions),
        # then preserve exactly that FP32 value for subsequent row consumers.
        del lowerer.row_cache_values[node]
        try:
            value = lowerer.vector_expression(node, indices, axis, predicate, body, cache)
        finally:
            lowerer.row_cache_values[node] = slot
        body.append(Instruction('arm_workspace_store', args=(predicate, offset, value)))
    cache[key] = value
    return value


def preferred_cached_rows(lowerer, nodes):
    # Keep the row-local working set bounded on the measured LX2 schedule.
    kernel = lowerer.kernel
    if len(nodes) > 2:
        slots = row_cache_storage(lowerer, nodes, enabled=True)
        nodes = tuple(nodes[slots.index(slot)] for slot in dict.fromkeys(slots))
    reassociated = any(n.op == 'sum' and dict(n.attrs).get('order') == 'reassociated'
                       for n in kernel.nodes)
    width = lowerer.schedule.tile[1]
    return (lowerer.lanes == 16 and (width == 32 or (width == 16 and reassociated))
            and len(kernel.outputs) == 1 and kernel.outputs[0].shape[-1] > 128
            and all(n.dtype.value == 'f32' for n in kernel.nodes)
            and sum(((n.shape[-1]*4+63)//64)*64 for n in nodes) <= 32768)


def _row_cache_coordinates(kernel):
    """Prove that cached values are consumed without a coordinate-changing view."""
    views = {'transpose', 'reshape', 'index'}
    if not any(node.op in views for node in kernel.nodes):
        return None
    reductions = {node for node in kernel.nodes if node.op in {'sum', 'min', 'max'}}
    changed, visited = set(), set()

    def visit(node, mapped=False):
        key = node, mapped
        if key in visited or node in reductions:
            return
        visited.add(key)
        if mapped:
            changed.add(node)
        for arg in node.args:
            visit(arg, mapped or node.op in views)

    for root in (*kernel.outputs, *(node.args[0] for node in reductions)):
        visit(root)
    return frozenset(kernel.nodes) - changed


def lower_cached_rows(lowerer, *, enabled=None):
    if enabled is False or not lowerer.region_vectorize:
        return None
    # The row fusion uses the existing reassociated reduction tree unchanged.
    # Cache only its pointwise operands, under the same bounded row policy.
    nodes = cached_row_nodes(lowerer, allow_reassociated=True,
                             row_coordinates=_row_cache_coordinates(lowerer.kernel))
    if nodes:
        from .sve_row_reuse import reuse_row_expressions
        nodes = reuse_row_expressions(lowerer, nodes)
    else:
        from .sve_expression_retention import seed_expressions
        nodes = seed_expressions(lowerer)
    if not nodes or (enabled is None and not preferred_cached_rows(lowerer, nodes)):
        return None
    from .sve_row_fusion import lower_row_fusion
    return lower_row_fusion(lowerer, cache_nodes=nodes)
