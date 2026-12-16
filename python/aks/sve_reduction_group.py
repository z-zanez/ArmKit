"""Share compatible reduction traversals while honoring each sum's order."""

import math

from .integer import INTEGER_OPS
from .lowering import Instruction, reduction_identity


_PURE = frozenset({'input', 'constant', 'arange', 'add', 'sub', 'mul', 'div',
                  'sqrt', 'abs', 'exp', 'log', 'tanh', 'sin', 'cos', 'pow', 'floor', 'ceil', 'trunc', 'round_even', 'cast', 'lt', 'gt', 'le',
                  'ge', 'eq', 'ne', 'select', 'logical_and', 'logical_or',
                  'logical_xor', 'logical_not', 'broadcast_to', 'transpose',
                  'reshape', 'index'}) | INTEGER_OPS


def adjacent_reduction_groups(nodes, materialized, once=()):
    """Do not cross another node, a lazy boundary, or an effectful expression."""
    pure = {}

    def stable(node):
        if node not in pure:
            pure[node] = (node in materialized or
                          (node.op in _PURE and all(stable(arg) for arg in node.args)))
        return pure[node]

    groups, group, signature = [], [], None
    for node in nodes:
        eligible = node.op in {'sum', 'min', 'max'} and stable(node.args[0])
        key = (node.args[0], node.attr('axis'), node.dtype.floating, node in once) if eligible else None
        if group and key is not None and key == signature and len(group) < 4:
            group.append(node)
        else:
            if group:
                groups.append(tuple(group))
            group, signature = [node], key
    if group:
        groups.append(tuple(group))
    return tuple(groups)


def expression_reduction_groups(nodes, materialized, once=()):
    """Fuse shared coordinate-local sources across unevaluated pure nodes only."""
    from .region_reuse import ordered_snapshots
    nodes = tuple(nodes)
    stable_reads = ordered_snapshots(nodes, materialized)
    facts = {}

    def collect(node):
        if node in facts:
            return facts[node]
        if node in materialized or node.op in {'input', 'sum', 'min', 'max'}:
            result = frozenset((node,)), frozenset((node,))
        elif node.op not in _PURE and not (node.op == 'gather' and node in stable_reads):
            result = None
        else:
            children = [collect(arg) for arg in node.args]
            if any(child is None for child in children):
                result = None
            else:
                dependencies = frozenset((node,)).union(*(child[0] for child in children))
                # Different coordinate maps must not claim a common vector load.
                shared = (frozenset((node,)) if node.op in {'transpose', 'reshape', 'index', 'gather'} else
                          frozenset((node,)).union(*(child[1] for child in children)))
                result = dependencies, shared
        facts[node] = result
        return result

    groups, group, deferred = [], [], []
    signature, shared, dependencies, expanded = None, set(), set(), False

    def flush():
        if group:
            groups.append(tuple(group))
        groups.extend((node,) for node in deferred)
        group.clear()
        deferred.clear()

    for node in nodes:
        reduction = node.op in {'sum', 'min', 'max'}
        source = node.args[0] if reduction else None
        info = collect(source) if reduction else None
        if info is not None:
            required, candidates = info
            useful = {n for n in candidates if n.op != 'constant' and n.shape == source.shape}
            family = ('independent32' if node.dtype.value in {'f32', 'i32'}
                      and node.attr('axis') < len(source.shape)-1 and source.shape[-1] > 1
                      else node.dtype.floating)
            key = source.shape, node.attr('axis'), family, node in once
            same_source = bool(group) and source is group[0].args[0]
            if (group and key == signature and len(group) < 4 and not required.intersection(group)
                    and (same_source or (shared.intersection(useful) and len(dependencies | required) <= 64))):
                expanded |= bool(deferred) or not same_source
                group.append(node)
                shared.update(useful)
                dependencies.update(required)
            else:
                flush()
                group.append(node)
                signature, shared, dependencies = key, set(useful), set(required)
        elif (group and (node.op in _PURE or node.op == 'gather' and node in stable_reads)
              and node not in materialized and node not in once
              and collect(node) is not None):
            # These nodes have no materialization here; their evaluation remains
            # inside the consuming reduction or output, with the same masks.
            deferred.append(node)
        else:
            flush()
            groups.append((node,))
            signature, shared, dependencies = None, set(), set()
    flush()
    return tuple(groups) if expanded else None


def reduction_groups(nodes, materialized, once=()):
    expanded = expression_reduction_groups(nodes, materialized, once)
    return expanded if expanded is not None else adjacent_reduction_groups(nodes, materialized, once)


def lower_reduction_group(lowerer, nodes, *, independent=None):
    """Call only for groups proven compatible by reduction_groups."""
    from .sve_axis_reduction import independent_reduction
    first = nodes[0]
    source, axis = first.args[0], first.attr('axis')
    if independent is None:
        independent = (independent_reduction(first) or
                       (len(source.shape) == 2 and axis == 0 and first.dtype.floating))
    if independent:
        return _independent(lowerer, nodes)
    return _horizontal(lowerer, nodes)


def _horizontal(lowerer, nodes, *, row_indices=None, row_body=None):
    from .sve_predicate_reduce import horizontal as predicate_horizontal
    predicates = predicate_horizontal(lowerer, nodes, row_indices=row_indices, row_body=row_body)
    if predicates is not None:
        return predicates
    if row_indices is None:
        from .sve_row_interleave import lower as interleave_rows
        interleaved = interleave_rows(lowerer, nodes)
        if interleaved is not None:
            return interleaved
    from .sve_extrema import group_horizontal
    extrema = group_horizontal(lowerer, nodes, row_indices=row_indices, row_body=row_body)
    if extrema is not None:
        return extrema
    source, axis = nodes[0].args[0], nodes[0].attr('axis')
    shape = source.shape[:axis] + source.shape[axis + 1:]
    if not math.prod(shape):
        return []
    floating = nodes[0].dtype.floating
    scalar = 'f32' if floating else 'i32'
    width = lowerer.schedule.tile[1] if floating else lowerer.lanes
    length = source.shape[axis]
    outer, inner = ([] if row_body is None else row_body), []
    output, chunk = lowerer.value('i64'), lowerer.value('i64')
    indices = lowerer.unravel(shape, output, outer) if row_indices is None else row_indices
    from .reduction_math import lower as staged_math
    staged = staged_math(lowerer, nodes, tuple(indices), outer)
    if staged is not None:
        if row_indices is not None:
            return staged
        for node, result in zip(nodes, staged):
            coordinates = list(indices)
            if node.attr('keepdims'):
                coordinates.insert(axis, lowerer.const(outer, 0))
            lowerer.materialized_store(node, tuple(coordinates), result, outer)
        return [Instruction('for', attrs={'iv': output, 'extent': math.prod(shape)}, body=outer)]
    from .sve_integer_reduce import register_accumulation, horizontal_values
    if register_accumulation(lowerer, nodes):
        results = horizontal_values(lowerer, nodes, indices, outer)
        if row_indices is not None:
            return results
        for node, result in zip(nodes, results):
            coordinates = list(indices)
            if node.attr('keepdims'):
                coordinates.insert(axis, lowerer.const(outer, 0))
            lowerer.materialized_store(node, tuple(coordinates), result, outer)
        return [Instruction('for', attrs={'iv': output, 'extent': math.prod(shape)}, body=outer)]
    trees = tuple(floating and n.op == 'sum' and dict(n.attrs).get('order') == 'reassociated' for n in nodes)
    accs = tuple(lowerer.value('vf32' if tree else scalar) for tree in trees)
    results = tuple(lowerer.value('vf32' if tree else scalar) for tree in trees)
    initials = tuple(lowerer.emit(outer, 'arm_splat', 'vf32', lowerer.const(outer, 0, scalar))
                     if tree else reduction_identity(n) for n, tree in zip(nodes, trees))
    updates = list(accs)
    start = lowerer.binary(inner, 'mul', chunk, lowerer.const(inner, width))
    for vector in range(width // lowerer.lanes):
        col = lowerer.binary(inner, 'add', start, lowerer.const(inner, vector * lowerer.lanes))
        predicate = lowerer.emit(inner, 'arm_predicate', 'vpred',
                                lowerer.binary(inner, 'sub', lowerer.const(inner, length), col))
        coordinates = list(indices)
        coordinates.insert(axis, lowerer.minimum(inner, col, lowerer.const(inner, max(0, length - 1)))
                           if floating else col)
        cache = {}
        for index, node in enumerate(nodes):
            value = lowerer.vector_expression(node.args[0], tuple(coordinates), axis, predicate, inner, cache)
            if trees[index]:
                added = lowerer.emit(inner, 'arm_add', 'vf32', predicate, updates[index], value)
                # Preserve partial sums in inactive tail lanes.
                updates[index] = lowerer.emit(inner, 'arm_select', 'vf32', predicate,
                                             predicate, added, updates[index])
            elif floating and node.op == 'sum':
                updates[index] = lowerer.emit(inner, 'arm_horizontal_sum', scalar,
                                             predicate, updates[index], value)
            else:
                part = lowerer.emit(inner, 'arm_horizontal_' + node.op + ('' if floating else '_i32'),
                                    scalar, predicate, value)
                operation = {'sum': 'add', 'max': 'maximum', 'min': 'minimum'}[node.op]
                updates[index] = lowerer.emit(inner, operation, scalar, updates[index], part)
    outer.append(Instruction('reduce_group', args=tuple(updates), attrs={
        'iv': chunk, 'extent': (length + width - 1) // width, 'accs': accs,
        'results': results, 'initials': initials}, body=inner))
    if any(trees):
        full = lowerer.emit(outer, 'arm_predicate', 'vpred', lowerer.const(outer, lowerer.lanes))
        results = tuple(lowerer.emit(outer, 'arm_horizontal_tree_sum', scalar, full, result)
                        if tree else result for result, tree in zip(results, trees))
    if row_indices is not None:
        return results
    for node, result in zip(nodes, results):
        coordinates = list(indices)
        if node.attr('keepdims'):
            coordinates.insert(axis, lowerer.const(outer, 0))
        lowerer.materialized_store(node, tuple(coordinates), result, outer)
    return [Instruction('for', attrs={'iv': output, 'extent': math.prod(shape)}, body=outer)]


def horizontal_values(lowerer, nodes, indices, body):
    return _horizontal(lowerer, nodes, row_indices=indices, row_body=body)


def _independent(lowerer, nodes):
    from .sve_column_interleave import lower
    interleaved = lower(lowerer, nodes)
    if interleaved is not None:
        return interleaved
    from .reduction_traversal import independent_traversal
    source, axis = nodes[0].args[0], nodes[0].attr('axis')
    shape = source.shape
    traversal = independent_traversal(shape, axis)
    prefix = traversal.prefix_shape
    width, length = traversal.width, shape[axis]
    if not math.prod(prefix) or not width:
        return []
    from .sve_reduction_tail import count as tail_count, lower as lower_tail
    tail = tail_count(lowerer, nodes)
    rows, chunks, inner = [], [], []
    line, chunk, position = (lowerer.value('i64') for _ in range(3))
    col = lowerer.binary(chunks, 'mul', chunk, lowerer.const(chunks, lowerer.lanes))
    predicate = lowerer.emit(chunks, 'arm_predicate', 'vpred',
                            lowerer.binary(chunks, 'sub', lowerer.const(chunks, width), col))
    coordinates = traversal.coordinates(lowerer.unravel(prefix, line, chunks), position, col)
    types = tuple(('f32', 'vf32') if node.dtype.floating else ('i32', 'vi32') for node in nodes)
    initials = tuple(lowerer.emit(chunks, 'arm_splat' if node.dtype.floating else 'arm_splat_i32', vector,
                     lowerer.const(chunks, reduction_identity(node), scalar))
                     for node, (scalar, vector) in zip(nodes, types))
    accs = tuple(lowerer.value(vector) for _, vector in types)
    results = tuple(lowerer.value(vector) for _, vector in types)
    cache = {}
    updates = []
    for node, acc in zip(nodes, accs):
        floating, vector = node.dtype.floating, acc.dtype
        value = lowerer.vector_expression(node.args[0], coordinates, traversal.vector_axis, predicate, inner, cache)
        if floating:
            operation = {'sum': 'add', 'max': 'maximum', 'min': 'minimum'}[node.op]
            updates.append(lowerer.emit(inner, 'arm_' + operation, vector, predicate, acc, value))
        elif node.op == 'sum':
            updates.append(lowerer.emit(inner, 'arm_integer_add', vector, predicate, acc, value))
        else:
            choose = lowerer.emit(inner, 'arm_integer_' + ('gt' if node.op == 'max' else 'lt'),
                                  'vpred', predicate, value, acc)
            updates.append(lowerer.emit(inner, 'arm_integer_select', vector, predicate, choose, value, acc))
    chunks.append(Instruction('reduce_group', args=tuple(updates), attrs={
        'iv': position, 'extent': length, 'accs': accs, 'results': results, 'initials': initials}, body=inner))
    offset = lowerer.binary(chunks, 'add',
                           lowerer.binary(chunks, 'mul', line, lowerer.const(chunks, width)), col)
    for node, result in zip(nodes, results):
        destination = lowerer.binary(chunks, 'add', offset,
                                    lowerer.workspace_base(chunks, lowerer.materialized[node][0], unit=4))
        chunks.append(Instruction('arm_workspace_store' if node.dtype.floating else 'arm_workspace_store_i32',
                                  args=(predicate, destination, result)))
    rows.append(Instruction('for', attrs={'iv': chunk, 'extent': (width - tail + lowerer.lanes - 1) // lowerer.lanes},
                            body=chunks))
    if tail:
        lower_tail(lowerer, nodes, tail, rows)
    return [Instruction('for', attrs={'iv': line, 'extent': math.prod(prefix)}, body=rows)]
