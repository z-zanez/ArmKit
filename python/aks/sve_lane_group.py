"""Share masked lane traversal for independent, remapped input reads."""
from .access_analysis import AccessAnalysis
from .lowering import Instruction
from .partition import POINTWISE


def _candidates(root, axis):
    if axis != len(root.shape) - 1 or axis < 0 or root.shape[axis] <= 1:
        return ()
    pending, seen, leaves = [root], set(), []
    access = AccessAnalysis()
    while pending:
        node = pending.pop()
        if node in seen: continue
        seen.add(node)
        if len(seen) > 64: return ()
        if node.op == 'reshape' and node.shape == root.shape:
            source = node.args[0]
            if source.shape and source.shape[-1] % node.shape[-1] == 0:
                continue  # This read already has a vector-coordinate mapping.
            while source.op == 'broadcast_to': source = source.args[0]
            if access.view(source) is None: return ()
            leaves.append(node)
        elif node.op in POINTWISE - {'after', 'broadcast_to'} and node.shape == root.shape:
            pending.extend(reversed(node.args))
        elif node.op == 'constant' or access.view(node) is not None:
            continue
        else:
            return ()
    return (tuple(leaves), frozenset(seen)) if 2 <= len(leaves) <= 4 else ()


def prime_lane_reads(lowerer, root, indices, axis, predicate, body, cache):
    """Reuse existing multi-state loops; never move effects or lazy evaluation."""
    if root.op not in POINTWISE - {'after', 'broadcast_to'}:
        return
    facts = getattr(lowerer, '_lane_read_groups', None)
    if facts is None:
        lowerer._lane_read_groups = facts = {}
    key = root, axis
    if key not in facts: facts[key] = _candidates(root, axis)
    if not facts[key]: return
    leaves, visited = facts[key]
    if any(n in lowerer.materialized or n in lowerer.region_values or n in lowerer.row_cache_values
           for n in visited):
        return
    nodes = tuple(n for n in leaves if lowerer.group_key(n, indices, axis) not in cache)
    if len(nodes) < 2: return
    inner, active_body = [], []
    lane = lowerer.value('i64')
    chosen = lowerer.emit(inner, 'arm_lane_predicate', 'vpred', predicate, lane)
    active = lowerer.emit(inner, 'arm_any', 'bool', chosen)
    coordinates = list(indices)
    coordinates[axis] = lowerer.binary(active_body, 'add', coordinates[axis], lane)
    initials, accs, results, updates, selected = [], [], [], [], []
    scalar_cache = {}
    for node in nodes:
        floating = node.dtype.floating
        scalar, vector = ('f32', 'vf32') if floating else ('i32', 'vi32')
        splat = 'arm_splat' if floating else 'arm_splat_i32'
        initials.append(lowerer.emit(body, splat, vector, lowerer.const(body, 0, scalar)))
        accs.append(lowerer.value(vector))
        results.append(lowerer.value(vector))
        selected.append(lowerer.value(vector))
        term = lowerer.cast(active_body, lowerer.expression(node, tuple(coordinates), active_body, scalar_cache), scalar)
        value = lowerer.emit(active_body, splat, vector, term)
        updates.append(lowerer.emit(active_body, 'arm_select' if floating else 'arm_integer_select',
            vector, predicate, chosen, value, accs[-1]))
    inner.append(Instruction('if_values', args=(active, *updates, *accs),
        attrs={'results': tuple(selected), 'then_count': len(active_body)}, body=active_body))
    body.append(Instruction('reduce_group', args=tuple(selected),
        attrs={'iv': lane, 'extent': lowerer.lanes, 'accs': tuple(accs),
               'results': tuple(results), 'initials': tuple(initials)}, body=inner))
    for node, value in zip(nodes, results):
        if node.dtype.value == 'bool':
            value = lowerer.emit(body, 'arm_to_predicate', 'vpred', predicate, value)
        cache[lowerer.group_key(node, indices, axis)] = value
