"""Interleave independent output vectors over stable private reductions."""
import math

from .lowering import Instruction, reduction_identity
from .reduction_traversal import independent_traversal


def select(lowerer, nodes):
    first = nodes[0]
    source, axis = first.args[0], first.attr('axis')
    if (len(source.shape) < 2 or axis == len(source.shape) - 1
            or source.shape[axis] < 2 * lowerer.lanes or len(nodes) > 2):
        return None
    traversal = independent_traversal(source.shape, axis)
    if not math.prod(traversal.prefix_shape) or traversal.width < 2 * lowerer.lanes:
        return None
    for node in nodes:
        value = node.args[0]
        while value.op == 'after' and lowerer.completed_capture_effect(value.args[0]):
            value = value.args[1]
        if (node.dtype.value != 'f32' or node.attr('axis') != axis
                or node.args[0].shape != source.shape or value not in lowerer.materialized
                or value in lowerer.filling_materialized
                or lowerer.materialized[value][1] != 'f32'):
            return None
    # At most eight accumulator vectors. Loads are from completed contiguous
    # snapshots, so there is no producer expression to inflate live registers.
    factor = 4 if traversal.width >= 4 * lowerer.lanes else 2
    return traversal, factor


def lower(lowerer, nodes):
    selection = select(lowerer, nodes)
    if selection is None:
        return None
    traversal, factor = selection
    width, length = traversal.width, traversal.shape[traversal.reduction_axis]
    rows, line = [], lowerer.value('i64')
    prefix = lowerer.unravel(traversal.prefix_shape, line, rows)

    def block(first, segments, container, *, full):
        inner, position = [], lowerer.value('i64')
        columns, predicates, initials, accs, results, updates = [], [], [], [], [], []
        for segment in range(segments):
            col = lowerer.binary(container, 'add', first, lowerer.const(container, segment * lowerer.lanes))
            active = (lowerer.const(container, lowerer.lanes) if full else
                      lowerer.binary(container, 'sub', lowerer.const(container, width), col))
            pg = lowerer.emit(container, 'arm_predicate', 'vpred', active)
            columns.append(col)
            predicates.append(pg)
            coordinates = traversal.coordinates(prefix, position, col)
            cache = {}
            for node in nodes:
                initials.append(lowerer.emit(container, 'arm_splat', 'vf32',
                    lowerer.const(container, reduction_identity(node), 'f32')))
                acc, result = lowerer.value('vf32'), lowerer.value('vf32')
                accs.append(acc)
                results.append(result)
                value = lowerer.vector_expression(node.args[0], coordinates,
                    traversal.vector_axis, pg, inner, cache)
                operation = {'sum': 'add', 'max': 'maximum', 'min': 'minimum'}[node.op]
                updates.append(lowerer.emit(inner, 'arm_' + operation, 'vf32', pg, acc, value))
        # Each output retains the original reduction order; only independent
        # columns advance together. No tree reduction or extra FP work occurs.
        container.append(Instruction('reduce_group', args=tuple(updates), attrs={
            'iv': position, 'extent': length, 'accs': tuple(accs), 'results': tuple(results),
            'initials': tuple(initials), 'interleaved_output_vectors': segments}, body=inner))
        for segment, (col, pg) in enumerate(zip(columns, predicates)):
            offset = lowerer.binary(container, 'add',
                lowerer.binary(container, 'mul', line, lowerer.const(container, width)), col)
            for index, node in enumerate(nodes):
                destination = lowerer.binary(container, 'add', offset,
                    lowerer.workspace_base(container, lowerer.materialized[node][0], unit=4))
                container.append(Instruction('arm_workspace_store',
                    args=(pg, destination, results[segment * len(nodes) + index])))

    span = factor * lowerer.lanes
    groups, group = [], lowerer.value('i64')
    first = lowerer.binary(groups, 'mul', group, lowerer.const(groups, span))
    block(first, factor, groups, full=True)
    rows.append(Instruction('for', attrs={'iv': group, 'extent': width // span}, body=groups))
    for first in range(width // span * span, width, lowerer.lanes):
        block(lowerer.const(rows, first), 1, rows, full=first + lowerer.lanes <= width)
    return [Instruction('for', attrs={'iv': line, 'extent': math.prod(traversal.prefix_shape)}, body=rows)]
