"""Keep associative FP32 extrema in SVE lanes until the final reduction."""
import math

from .lowering import Instruction, reduction_identity


def eligible(lowerer, nodes):
    target = getattr(lowerer, 'target', None)
    return (target is not None and target.sve_bits == 512
            and all(n.op in ('max', 'min') and n.dtype.value == 'f32' for n in nodes)
            and nodes[0].args[0].shape[nodes[0].attr('axis')] >= 4 * lowerer.lanes)


def values(lowerer, nodes, indices, outer):
    axis = nodes[0].attr('axis')
    length = nodes[0].args[0].shape[axis]
    width = lowerer.schedule.tile[1]
    vectors = width // lowerer.lanes
    full = lowerer.emit(outer, 'arm_predicate', 'vpred', lowerer.const(outer, lowerer.lanes))
    initials = tuple(lowerer.emit(outer, 'arm_splat', 'vf32',
        lowerer.const(outer, reduction_identity(node), 'f32')) for node in nodes for _ in range(vectors))
    accs = tuple(lowerer.value('vf32') for _ in initials)
    results = tuple(lowerer.value('vf32') for _ in initials)
    inner, chunk = [], lowerer.value('i64')
    base = lowerer.binary(inner, 'mul', chunk, lowerer.const(inner, width))
    updates = [None] * len(accs)
    for vector in range(vectors):
        col = lowerer.binary(inner, 'add', base, lowerer.const(inner, vector * lowerer.lanes))
        coordinates = list(indices)
        coordinates.insert(axis, col)
        cache = {}
        for i, node in enumerate(nodes):
            index = i * vectors + vector
            value = lowerer.vector_expression(node.args[0], tuple(coordinates), axis, full, inner, cache)
            op = 'arm_maximum' if node.op == 'max' else 'arm_minimum'
            updates[index] = lowerer.emit(inner, op, 'vf32', full, accs[index], value)
    outer.append(Instruction('reduce_group', args=tuple(updates), attrs={
        'iv': chunk, 'extent': length // width, 'accs': accs,
        'results': results, 'initials': initials}, body=inner))
    results = list(results)
    for vector in range(vectors):
        count = length % width - vector * lowerer.lanes
        if count <= 0:
            continue
        predicate = lowerer.emit(outer, 'arm_predicate', 'vpred', lowerer.const(outer, count))
        coordinates = list(indices)
        coordinates.insert(axis, lowerer.const(outer, length // width * width + vector * lowerer.lanes))
        cache = {}
        for i, node in enumerate(nodes):
            index = i * vectors + vector
            value = lowerer.vector_expression(node.args[0], tuple(coordinates), axis, predicate, outer, cache)
            op = 'arm_maximum' if node.op == 'max' else 'arm_minimum'
            update = lowerer.emit(outer, op, 'vf32', predicate, results[index], value)
            # Predicated arithmetic leaves inactive lanes unspecified.
            results[index] = lowerer.emit(outer, 'arm_select', 'vf32', predicate, predicate, update, results[index])
    scalars = []
    for i, node in enumerate(nodes):
        value = results[i * vectors]
        op = 'arm_maximum' if node.op == 'max' else 'arm_minimum'
        for partial in results[i * vectors + 1:(i + 1) * vectors]:
            value = lowerer.emit(outer, op, 'vf32', full, value, partial)
        scalars.append(lowerer.emit(outer, 'arm_horizontal_' + node.op, 'f32', full, value))
    return tuple(scalars)


def horizontal(lowerer, node):
    if not eligible(lowerer, (node,)):
        return None
    count = math.prod(node.shape)
    if not count:
        return []
    outer, row = [], lowerer.value('i64')
    indices = list(lowerer.unravel(node.shape, row, outer))
    reduced = list(indices)
    if node.attr('keepdims'):
        reduced.pop(node.attr('axis'))
    result, = values(lowerer, (node,), reduced, outer)
    lowerer.materialized_store(node, tuple(indices), result, outer)
    return [Instruction('for', attrs={'iv': row, 'extent': count}, body=outer)]


def group_horizontal(lowerer, nodes, *, row_indices=None, row_body=None):
    if not eligible(lowerer, nodes):
        return None
    source, axis = nodes[0].args[0], nodes[0].attr('axis')
    shape = source.shape[:axis] + source.shape[axis + 1:]
    if not math.prod(shape):
        return []
    outer = [] if row_body is None else row_body
    row = lowerer.value('i64')
    indices = lowerer.unravel(shape, row, outer) if row_indices is None else row_indices
    results = values(lowerer, nodes, indices, outer)
    if row_indices is not None:
        return results
    for node, result in zip(nodes, results):
        coordinates = list(indices)
        if node.attr('keepdims'):
            coordinates.insert(axis, lowerer.const(outer, 0))
        lowerer.materialized_store(node, tuple(coordinates), result, outer)
    return [Instruction('for', attrs={'iv': row, 'extent': math.prod(shape)}, body=outer)]
