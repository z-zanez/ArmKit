"""Fill retained expressions during their first complete vector consumer."""

import math
from dataclasses import replace

from .lowering import Instruction


_POINTWISE = frozenset({'add', 'sub', 'mul', 'div', 'fma', 'sqrt', 'abs',
    'exp', 'log', 'tanh', 'sin', 'cos', 'floor', 'ceil', 'trunc', 'round_even',
    'cast', 'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select', 'logical_and',
    'logical_or', 'logical_xor', 'logical_not'})


def complete_vector_use(root, producer, materialized):
    """Return (used, complete) without crossing an existing snapshot.

    Every path to the producer must preserve its complete coordinate domain
    and use vector_expression, rather than a scalar fallback.
    """
    memo = {}

    def visit(node):
        if node is producer:
            return True, True
        if node in materialized:
            return False, True
        if node in memo:
            return memo[node]
        arguments = node.args[1:] if node.op == 'after' else node.args
        children = [(arg, visit(arg)) for arg in arguments]
        used = any(info[0] for _, info in children)
        complete = all(info[1] for _, info in children)
        if used:
            if node.op in _POINTWISE or node.op == 'after':
                complete &= all(arg.shape == node.shape for arg, info in children if info[0])
                complete &= not (node.op == 'cast' and node.dtype.value == 'bf16'
                                  and node.args[0].dtype.value == 'i32')
            elif node.op == 'transpose':
                pass
            elif node.op == 'reshape':
                from .sve_reduction import unit_reshape_axes
                complete &= unit_reshape_axes(node.args[0].shape, node.shape) is not None
            else:
                complete = False
        memo[node] = used, complete
        return used, complete

    return visit(root)


def row_major_use(root, producer, materialized):
    """Keep the producer's vector grouping and avoid a transposed cache fill."""
    used, full = complete_vector_use(root, producer, materialized)
    if not used or not full:
        return False
    pending, seen = [root], set()
    while pending:
        node = pending.pop()
        if node in seen or node is producer or node in materialized:
            continue
        seen.add(node)
        if not complete_vector_use(node, producer, materialized)[0]:
            continue
        if node.op == 'transpose':
            return False
        if node.op == 'reshape' and node.shape[-1:] != node.args[0].shape[-1:]:
            return False
        pending.extend(node.args[1:] if node.op == 'after' else node.args)
    return True


def consumer_groups(groups, shared, materialized, *, once=()):
    """Prefer a ready row scan over packing as a shared producer's first use.

    Cross only unevaluated pointwise/view nodes, never another materialization
    or effect. The moved reduction may not depend on the matrix it overtakes.
    """
    # Large column sums can retain an exp specifically for its matrix user,
    # even when the ordinary expression cache deliberately omits it. Give
    # that existing consumer the same ordering opportunity as cached values.
    preferred = set(shared)
    for group in groups:
        if not all(n.op == 'sum' and n.dtype.value == 'f32' and n.attr('axis') == 0
                   and dict(n.attrs).get('order') == 'reassociated' and n not in once
                   for n in group):
            continue
        for reduction in group:
            value = reduction.args[0]
            while value.op == 'after':
                value = value.args[1]
            if (value.op == 'exp' and len(value.shape) == 2
                    and math.prod(value.shape) > 16384
                    and value not in materialized and value not in once):
                preferred.add(value)
    if not preferred:
        return groups
    result = list(groups)
    movable = _POINTWISE | {'constant', 'reshape', 'transpose', 'broadcast_to', 'after'}
    i = 0
    while i < len(result):
        group = result[i]
        matrix = group[0]
        if len(group) != 1 or matrix.op != 'matmul' or matrix in once:
            i += 1
            continue
        j = i + 1
        while j < len(result) and all((n.op == 'input' or (n.op in movable and n not in materialized))
                                     and n not in once for n in result[j]):
            j += 1
        if j >= len(result):
            break
        reduction = result[j]
        if not all(n.op in {'sum', 'max', 'min'} and n.dtype.floating and n not in once
                   and (n.attr('axis') == len(n.args[0].shape)-1 or
                        len(n.args[0].shape) == 2 and n.attr('axis') == 0) for n in reduction):
            i += 1
            continue
        pending, dependencies = list(reduction), set()
        while pending:
            node = pending.pop()
            if node in dependencies:
                continue
            dependencies.add(node)
            pending.extend(node.args)
        from .consumer_reduction import column_operand_use
        vertical = reduction[0].attr('axis') == 0 and len(reduction[0].args[0].shape) == 2
        useful = any(any(row_major_use(n.args[0], p, materialized) for n in reduction)
                     and (any(column_operand_use(a, p, axis) for axis, a in enumerate(matrix.args)) if vertical else
                          any(complete_vector_use(a, p, materialized)[0] for a in matrix.args))
                     for p in preferred)
        if matrix not in dependencies and useful:
            result.insert(i, result.pop(j))
            i += 1
        i += 1
    return tuple(result)


def lower_consumer(lowerer, group, cached, *, once=()):
    """Return None unless all newly retained values can be filled in this scan."""
    from .consumer_reduction import lower_packed_consumer, lower_uncached_stream
    packed = lower_packed_consumer(lowerer, group, cached, once=once)
    if packed is None:
        packed = lower_uncached_stream(lowerer, group, cached, once=once)
    if packed is not None:
        return packed
    from .consumer_fp32 import lower_column_snapshot
    column = lower_column_snapshot(lowerer, group, cached, once=once)
    if column is not None:
        return column
    from .consumer_packing import uncached_producer
    compact = uncached_producer(lowerer, group, once=once) if not cached else None
    if compact is not None:
        cached = (compact,)
    if not cached or not lowerer.region_vectorize or any(n in once for n in group):
        return None
    if compact is None and any(n.dtype.value != 'f32' or not 1 < math.prod(n.shape) <= 16384 for n in cached):
        return None
    matrix = len(group) == 1 and group[0].op == 'matmul'
    if matrix:
        from .region_sme import RegionSMELowerer
        if not isinstance(lowerer, RegionSMELowerer):
            return None
        roots = group[0].args
        if (roots[0].dtype.value not in {'i8', 'f16', 'bf16'}
                or any(len(n.shape) != 2 or not math.prod(n.shape) for n in roots)):
            return None
        if lowerer.target.sve_bits != lowerer.target.sme_bits:
            return None
    elif all(n.op in {'sum', 'max', 'min'} and n.dtype.floating
             and math.prod(n.shape) and math.prod(n.args[0].shape)
             and n.attr('axis') == len(n.args[0].shape)-1 for n in group):
        roots = tuple(n.args[0] for n in group)
    elif all(n.op in {'sum', 'max', 'min'} and n.dtype.value in {'f32', 'i32'}
             and math.prod(n.shape) and math.prod(n.args[0].shape)
             and n.args[0].shape == group[0].args[0].shape
             and n.attr('axis') == group[0].attr('axis')
             and n.attr('axis') < len(n.args[0].shape)-1
             and n.args[0].shape[-1] > 1 for n in group):
        # Independent lanes cover the full producer once, retaining each
        # reduction's original coordinate order and accumulator type.
        roots = tuple(n.args[0] for n in group)
    else:
        return None
    for value in cached:
        uses = [complete_vector_use(root, value, lowerer.materialized) for root in roots]
        if not any(used for used, _ in uses) or not all(full for _, full in uses):
            return None
        if any(used and not row_major_use(root, value, lowerer.materialized)
               for root, (used, _) in zip(roots, uses)):
            return None
        if matrix and uses[0][0]:
            return None
        if matrix and sum(used for used, _ in uses) != 1:
            return None
        if matrix and any(used and root in lowerer.packing_once
                          for root, (used, _) in zip(roots, uses)):
            return None

    body = []
    previous = lowerer.filling_materialized
    lowerer.filling_materialized = frozenset(cached)
    try:
        from .consumer_packing import compact_producers
        with compact_producers(lowerer, group, cached, body):
            for value in cached:
                lowerer.reserve_materialized(value)
                body.append(lowerer.workspace_begin(value))
            if matrix:
                lowerer.reserve_materialized(group[0])
                body += lowerer.materialize_matrix(group[0])
            else:
                body += lowerer.materialize_reductions(group)
    finally:
        lowerer.filling_materialized = previous
    return body


def fill_vector(lowerer, node, indices, axis, predicate, body, cache):
    from .consumer_packing import fill_compact
    packed = fill_compact(lowerer, node, indices, axis, predicate, body, cache)
    if packed is not None:
        return packed
    source = replace(node)
    from .select_math import cloned_value
    cloned_value(lowerer, source, node)
    value = lowerer.vector_expression(source, indices, axis, predicate, body, cache)
    base, _ = lowerer.materialized[node]
    stride = math.prod(node.shape[axis + 1:]) if axis >= 0 else 0
    if stride == 1:
        offset = lowerer.linear_offset(node.shape, indices, body, base // 4)
        body.append(Instruction('arm_workspace_store', args=(predicate, offset, value)))
    else:
        offset = lowerer.linear_offset(node.shape, indices, body)
        if axis < 0:
            first = lowerer.emit(body, 'arm_predicate', 'vpred', lowerer.const(body, 1))
            predicate = lowerer.emit(body, 'arm_logical_and', 'vpred', predicate, predicate, first)
        offsets = lowerer.emit(body, 'arm_index_i32', 'vi32', lowerer.cast(body, offset, 'i32'),
                               lowerer.const(body, stride, 'i32'))
        body.append(Instruction('arm_scatter_store', args=(predicate, offsets, value),
                                attrs={'workspace': base, 'storage': 'f32', '_workspace_base': base}))
    return value
