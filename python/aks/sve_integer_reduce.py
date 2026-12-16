"""Keep associative integer horizontal reductions in SVE lanes until the end."""
import math
from .lowering import Instruction, reduction_identity


def streaming_sum(d):
    """Accumulate cheap full-width integer expressions without packing inputs."""
    if (len(d.kernel.outputs) != 1 or d.region_plan or d.buffer_refs or not d.region_vectorize
            or d.schedule.vector_loop != 'masked' or d.preparations):
        return None
    root = d.kernel.outputs[0]
    if root.op != 'sum' or root.dtype.value != 'i32' or set(d.materialized) - {root}:
        return None
    term = root.args[0]
    axis = root.attr('axis')
    if axis != len(term.shape)-1 or term.shape[axis] < 4*d.lanes:
        return None
    cheap = {'input', 'constant', 'mul', 'add', 'sub', 'bit_and', 'bit_or', 'bit_xor'}
    if (len(d.kernel.nodes) > 16 or any(n.op not in cheap or n.dtype.value != 'i32'
            or (n.shape and n.shape != term.shape) for n in d.kernel.nodes if n is not root)):
        return None
    length = term.shape[axis]
    rows, inner = [], []
    row, group = d.value('i64'), d.value('i64')
    prefix = d.unravel(term.shape[:-1], row, rows)
    full = d.emit(rows, 'arm_full_predicate', 'vpred')
    zero = d.emit(rows, 'arm_splat_i32', 'vi32', d.const(rows, 0, 'i32'))
    # Independent chains hide integer multiply-accumulate latency on full vectors.
    width = 4 * d.lanes
    block = d.binary(inner, 'mul', group, d.const(inner, width))
    accs = tuple(d.value('vi32') for _ in range(4))
    results = tuple(d.value('vi32') for _ in accs)

    def add_vector(body, col, pg, acc):
        cache = {}
        terms = term.args if term.op == 'mul' else (term,)
        values = [d.vector_expression(v, (*prefix, col), axis, pg, body, cache) for v in terms]
        return d.emit(body, 'arm_masked_mla_i32' if term.op == 'mul' else 'arm_masked_add_i32',
                      'vi32', pg, acc, *values)

    previous = getattr(d, 'direct_read_views', ())
    d.direct_read_views = set(d.kernel.inputs)
    try:
        updates = tuple(add_vector(inner, d.binary(inner, 'add', block, d.const(inner, i*d.lanes)), full, acc)
                        for i, acc in enumerate(accs))
        groups, tail = divmod(length, width)
        rows.append(Instruction('reduce_group', args=updates, attrs=dict(iv=group, extent=groups,
                    accs=accs, results=results, initials=(zero,)*len(accs)), body=inner))
        partials = list(results)
        for i, delta in enumerate(range(0, tail, d.lanes)):
            pg = full if tail-delta >= d.lanes else d.emit(rows, 'arm_predicate', 'vpred', d.const(rows, tail-delta))
            partials[i] = add_vector(rows, d.const(rows, groups*width+delta), pg, partials[i])
    finally:
        d.direct_read_views = previous
    left = d.emit(rows, 'arm_integer_add', 'vi32', full, partials[0], partials[1])
    right = d.emit(rows, 'arm_integer_add', 'vi32', full, partials[2], partials[3])
    combined = d.emit(rows, 'arm_integer_add', 'vi32', full, left, right)
    total = d.emit(rows, 'arm_horizontal_sum_i32', 'i32', full, combined)
    rows.append(Instruction('store', args=(row, total), attrs={'output': 0}))
    d.workspace_buffers.clear()
    return d.make_program([Instruction('for', attrs=dict(iv=row, extent=math.prod(term.shape[:-1])),
                                       body=rows)], workspace_bytes=0)


def register_accumulation(lowerer, nodes):
    first = nodes[0]
    return not first.dtype.floating and first.args[0].shape[first.attr('axis')] > lowerer.lanes


def horizontal_values(lowerer, nodes, indices, outer):
    axis = nodes[0].attr('axis')
    length = nodes[0].args[0].shape[axis]
    initials = tuple(lowerer.emit(outer, 'arm_splat_i32', 'vi32',
        lowerer.const(outer, reduction_identity(node), 'i32')) for node in nodes)
    accs = tuple(lowerer.value('vi32') for _ in nodes)
    results = tuple(lowerer.value('vi32') for _ in nodes)
    inner, chunk = [], lowerer.value('i64')
    start = lowerer.binary(inner, 'mul', chunk, lowerer.const(inner, lowerer.lanes))
    predicate = lowerer.emit(inner, 'arm_predicate', 'vpred',
        lowerer.binary(inner, 'sub', lowerer.const(inner, length), start))
    coordinates = list(indices)
    coordinates.insert(axis, start)
    updates, cache = [], {}
    for node, acc in zip(nodes, accs):
        value = lowerer.vector_expression(node.args[0], tuple(coordinates), axis, predicate, inner, cache)
        if node.op == 'sum':
            added = lowerer.emit(inner, 'arm_integer_add', 'vi32', predicate, acc, value)
            # Inactive lanes must retain prior chunks, not the unspecified
            # inactive values of the predicated arithmetic operation.
            update = lowerer.emit(inner, 'arm_integer_select', 'vi32', predicate, predicate, added, acc)
        else:
            choose = lowerer.emit(inner, 'arm_integer_' + ('gt' if node.op == 'max' else 'lt'),
                                 'vpred', predicate, value, acc)
            update = lowerer.emit(inner, 'arm_integer_select', 'vi32', predicate, choose, value, acc)
        updates.append(update)
    outer.append(Instruction('reduce_group', args=tuple(updates), attrs={
        'iv': chunk, 'extent': (length + lowerer.lanes - 1) // lowerer.lanes,
        'accs': accs, 'results': results, 'initials': initials}, body=inner))
    full = lowerer.emit(outer, 'arm_predicate', 'vpred', lowerer.const(outer, lowerer.lanes))
    return tuple(lowerer.emit(outer, 'arm_horizontal_' + node.op + '_i32', 'i32', full, value)
                 for node, value in zip(nodes, results))
