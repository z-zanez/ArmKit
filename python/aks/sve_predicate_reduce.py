"""Reduce numeric Boolean casts without materializing integer vector lanes."""
import math

from .lowering import Instruction


def count_output(d):
    """Count a terminal Boolean mask directly while its predicate is live."""
    if (len(d.kernel.outputs) != 1 or not d.region_vectorize or d.region_plan
            or d.schedule.output_layout != 'contiguous'):
        return None
    root = d.kernel.outputs[0]
    if root.op != 'sum' or root.dtype.value != 'i32' or root.args[0].op != 'cast':
        return None
    flag = root.args[0].args[0]
    axis = root.attr('axis')
    if flag.dtype.value != 'bool' or axis != len(flag.shape) - 1 or not all(flag.shape):
        return None
    allowed = {'input', 'constant', 'arange', 'lt', 'le', 'gt', 'ge', 'eq', 'ne',
               'cast', 'logical_not', 'logical_or', 'logical_xor', 'logical_and',
               'add', 'sub', 'mul', 'select', 'take', 'modulo', 'floor_div'}
    if (set(d.materialized) != {root} or d.preparations or
            set(d.workspace_buffers) != {d.materialized[root][0]} or any(
                n is not root and (n.op not in allowed or n.dtype.value not in {
                    'i8', 'u8', 'i32', 'f32', 'bool'}) for n in d.kernel.nodes)):
        return None
    from .static_indices import in_bounds
    if any(n.op in {'modulo', 'floor_div'} and (n.args[1].op != 'constant'
           or n.args[1].shape or n.args[1].attr('value') <= 0) for n in d.kernel.nodes):
        return None
    if any(n.op == 'take' and not in_bounds(n.args[1], n.args[0].shape[n.attr('axis')])
           for n in d.kernel.nodes):
        return None
    length = flag.shape[axis]
    rows, steps = [], []
    row, chunk = d.value('i64'), d.value('i64')
    prefix = d.unravel(flag.shape[:-1], row, rows)
    base = d.binary(steps, 'mul', chunk, d.const(steps, d.lanes))
    active = d.emit(steps, 'arm_predicate', 'vpred',
                    d.binary(steps, 'sub', d.const(steps, length), base))
    previous = getattr(d, 'direct_read_views', ())
    d.direct_read_views = set(d.kernel.inputs)
    try:
        mask = d.vector_expression(flag, (*prefix, base), axis, active, steps, {})
    finally:
        d.direct_read_views = previous
    count = d.emit(steps, 'arm_count_true', 'i64', active, mask)
    acc, final = d.value('i64'), d.value('i64')
    update = d.binary(steps, 'add', acc, count)
    rows.append(Instruction('reduce', final, (update,), {
        'iv': chunk, 'extent': (length + d.lanes - 1) // d.lanes, 'acc': acc, 'initial': 0}, steps))
    rows.append(Instruction('store', args=(row, d.cast(rows, final, 'i32')), attrs={'output': 0}))
    d.workspace_buffers.clear()
    d.materialized.clear()
    d.reductions.clear()
    d.workspace_bytes = d.workspace_floats = 0
    return d.make_program([Instruction('for', attrs={'iv': row, 'extent': math.prod(flag.shape[:-1])},
                                       body=rows)])


def horizontal(lowerer, nodes, *, row_indices=None, row_body=None):
    if any(node.op not in {'min', 'max'} or node.dtype.value not in {'f32', 'i32'}
           or node.args[0].op != 'cast' or node.args[0].args[0].dtype.value != 'bool'
           or node.args[0].shape[node.attr('axis')] == 0 for node in nodes):
        return None
    if any(node.args[0] in lowerer.materialized for node in nodes):
        return None
    axis = nodes[0].attr('axis')
    shape = nodes[0].args[0].shape
    length = shape[axis]
    outer_shape = shape[:axis] + shape[axis+1:]
    if not math.prod(outer_shape):
        return []
    outer = [] if row_body is None else row_body
    output = lowerer.value('i64')
    indices = lowerer.unravel(outer_shape, output, outer) if row_indices is None else row_indices
    full = lowerer.emit(outer, 'arm_predicate', 'vpred', lowerer.const(outer, lowerer.lanes))
    empty = lowerer.emit(outer, 'arm_predicate', 'vpred', lowerer.const(outer, 0))
    accs = tuple(lowerer.value('vpred') for _ in nodes)
    results = tuple(lowerer.value('vpred') for _ in nodes)
    inner, chunk = [], lowerer.value('i64')
    start = lowerer.binary(inner, 'mul', chunk, lowerer.const(inner, lowerer.lanes))
    pg = lowerer.emit(inner, 'arm_predicate', 'vpred',
        lowerer.binary(inner, 'sub', lowerer.const(inner, length), start))
    coordinates = list(indices)
    coordinates.insert(axis, start)
    updates, cache = [], {}
    for node, acc in zip(nodes, accs):
        value = lowerer.vector_expression(node.args[0].args[0], tuple(coordinates), axis, pg, inner, cache)
        # Min tracks false lanes; inactive tail lanes must never contribute.
        value = (lowerer.emit(inner, 'arm_logical_not', 'vpred', pg, value) if node.op == 'min'
                 else lowerer.emit(inner, 'arm_logical_and', 'vpred', full, pg, value))
        updates.append(lowerer.emit(inner, 'arm_logical_or', 'vpred', full, acc, value))
    outer.append(Instruction('reduce_group', args=tuple(updates), attrs={
        'iv': chunk, 'extent': (length+lowerer.lanes-1)//lowerer.lanes,
        'accs': accs, 'results': results, 'initials': (empty,)*len(nodes)}, body=inner))
    values = []
    for node, result in zip(nodes, results):
        value = lowerer.emit(outer, 'arm_any', 'bool', result)
        if node.op == 'min':
            value = lowerer.emit(outer, 'logical_not', 'bool', value)
        value = lowerer.cast(outer, value, node.dtype.value)
        values.append(value)
        if row_indices is None:
            coordinates = list(indices)
            if node.attr('keepdims'):
                coordinates.insert(axis, lowerer.const(outer, 0))
            lowerer.materialized_store(node, tuple(coordinates), value, outer)
    if row_indices is not None:
        return tuple(values)
    return [Instruction('for', attrs={'iv': output, 'extent': math.prod(outer_shape)}, body=outer)]
