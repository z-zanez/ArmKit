"""Interleave independent ordered row reductions without reassociation."""
import math

from .lowering import Instruction, reduction_identity


def lower(lowerer, nodes):
    source, axis = nodes[0].args[0], nodes[0].attr('axis')
    shape = source.shape[:axis] + source.shape[axis + 1:]
    count, length = math.prod(shape), source.shape[axis]
    if (axis != len(source.shape) - 1 or count < 2 or length < 2 * lowerer.lanes
            or len(nodes) > 2 or not any(n.op == 'sum' for n in nodes)
            or any(n.dtype.value != 'f32' or dict(n.attrs).get('order') == 'reassociated'
                   for n in nodes)):
        return None
    # Row-local scalar substitutions belong to another enclosing schedule.
    if lowerer.row_cache_values:
        return None
    rows = []
    group, chunk = lowerer.value('i64'), lowerer.value('i64')
    first = lowerer.binary(rows, 'mul', group, lowerer.const(rows, 2))
    row_ids = (first, lowerer.binary(rows, 'add', first, lowerer.const(rows, 1)))
    indices = [lowerer.unravel(shape, row, rows) for row in row_ids]
    results = values(tuple((lowerer, nodes, index) for index in indices), rows, chunk=chunk)
    for lane, coordinates in enumerate(indices):
        for index, node in enumerate(nodes):
            output = (*coordinates, lowerer.const(rows, 0)) if node.attr('keepdims') else coordinates
            lowerer.materialized_store(node, output, results[lane][index], rows)
    body = [Instruction('for', attrs={'iv': group, 'extent': count // 2,
                                      'interleaved_reduction_rows': 2}, body=rows)]
    if count % 2:
        from .sve_reduction_group import horizontal_values
        coordinates = lowerer.unravel(shape, lowerer.const(body, count - 1), body)
        tail = horizontal_values(lowerer, nodes, coordinates, body)
        for node, value in zip(nodes, tail):
            output = (*coordinates, lowerer.const(body, 0)) if node.attr('keepdims') else coordinates
            lowerer.materialized_store(node, output, value, body)
    return body


def values(entries, body, *, chunk=None):
    """Reduce independent row contexts; each owns its scalar bindings/cache."""
    lowerer, nodes, _ = entries[0]
    axis = nodes[0].attr('axis')
    length, width = nodes[0].args[0].shape[axis], lowerer.schedule.tile[1]
    chunk = lowerer.value('i64') if chunk is None else chunk
    inner = []
    flattened = tuple(node for _, group, _ in entries for node in group)
    accs = tuple(lowerer.value('f32') for _ in flattened)
    results = tuple(lowerer.value('f32') for _ in accs)
    updates = list(accs)
    start = lowerer.binary(inner, 'mul', chunk, lowerer.const(inner, width))
    consume_rows = False
    for vector in range(width // lowerer.lanes):
        col = lowerer.binary(inner, 'add', start, lowerer.const(inner, vector * lowerer.lanes))
        predicate = lowerer.emit(inner, 'arm_predicate', 'vpred',
                                lowerer.binary(inner, 'sub', lowerer.const(inner, length), col))
        safe = lowerer.minimum(inner, col, lowerer.const(inner, length - 1))
        terms, expressions = [], []
        for owner, group, coordinates in entries:
            coordinates = (*coordinates, safe)
            cache, expression = {}, []
            terms.extend(owner.vector_expression(n.args[0], coordinates, axis, predicate, expression, cache)
                         for n in group)
            expressions.append(expression)
        consumers = [[] for _ in entries]
        lane_ends = []
        offset = 0
        for _, group, _ in entries:
            offset += len(group)
            lane_ends.append(offset)
        for index, (node, value) in enumerate(zip(flattened, terms)):
            consumer = consumers[next(i for i, end in enumerate(lane_ends) if index < end)]
            if node.op == 'sum':
                updates[index] = lowerer.emit(consumer, 'arm_horizontal_sum', 'f32',
                                             predicate, updates[index], value)
            else:
                part = lowerer.emit(consumer, 'arm_horizontal_' + node.op, 'f32', predicate, value)
                updates[index] = lowerer.emit(consumer, 'maximum' if node.op == 'max' else 'minimum',
                                             'f32', updates[index], part)
        from .register_pressure import acyclic_simd_liveness
        lookahead = [ins for block in (*expressions, *consumers) for ins in block]
        pressure = acyclic_simd_liveness(lookahead + [Instruction('live_out', args=tuple(updates))])
        # Release each row before entering a repair loop or a high-pressure region.
        immediate = pressure is None or pressure['simd_values'] > 24 or pressure['predicate_values'] > 8
        consume_rows |= immediate
        inner.extend([ins for pair in zip(expressions, consumers) for block in pair for ins in block]
                     if immediate else lookahead)
    body.append(Instruction('reduce_group', args=tuple(updates), attrs={
        'iv': chunk, 'extent': (length + width - 1) // width, 'accs': accs,
        'results': results, 'initials': tuple(reduction_identity(n) for n in flattened),
        'interleave_order': 'consume-row' if consume_rows else 'lookahead'}, body=inner))
    offset, separated = 0, []
    for _, group, _ in entries:
        separated.append(results[offset:offset + len(group)])
        offset += len(group)
    return tuple(separated)
