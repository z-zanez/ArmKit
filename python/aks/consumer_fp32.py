"""Share column-reduction snapshots with compatible FP32 matrix operands."""
from dataclasses import replace
import math

from .lowering import Instruction, reduction_identity


def snapshot_base(driver, operand, axis):
    shared = getattr(driver, 'shared_floating', {}).get(operand)
    if shared is not None and shared[1] == axis:
        return shared[0]
    panel = getattr(driver, 'fp32_panel_operands', {}).get(operand)
    if panel is not None and axis == 1:
        return panel[0]
    if operand.dtype.value != 'f32' or len(operand.shape) != 2:
        return None
    node, transposed = operand, axis == 0
    while node not in driver.materialized:
        if node.op == 'transpose' and node.attr('axes') == (1, 0):
            transposed = not transposed
            node = node.args[0]
        elif node.op == 'after' and driver.completed_capture_effect(node.args[0]):
            node = node.args[1]
        else:
            return None
    slot, storage = driver.materialized[node]
    return slot if not transposed and storage == 'f32' and node not in driver.filling_materialized else None


def consumer_frontier(driver, group, producer, *, element_limit=16384, prepared=()):
    if (not hasattr(driver, 'packing_consumers') or driver.resident_matrices
            or producer.dtype.value != 'f32' or len(producer.shape) != 2
            or math.prod(producer.shape) <= 1
            or element_limit is not None and math.prod(producer.shape) > element_limit):
        return None
    from .consumer_frontier import column_frontier
    return column_frontier(producer,group,users=driver.packing_consumers,
        outputs=driver.packing_outputs,once=driver.packing_once,
        completed=driver.completed_capture_effect,prepared=prepared)


def compatible_consumers(driver, group, producer, *, element_limit=16384):
    return consumer_frontier(driver,group,producer,element_limit=element_limit) is not None


def lower_column_snapshot(driver, group, cached, *, once=()):
    from .consumer_matrix_stream import lower
    stream = lower(driver, group, cached, once=once)
    if stream is not None:
        return stream
    from .consumer_reduction import vertical_group, _invariant_cache
    if (not driver.region_vectorize or not vertical_group(group)
            or any(n in once for n in group)):
        return None
    uncached = not cached
    if uncached:
        producer = group[0].args[0]
        while producer.op == 'after' and driver.completed_capture_effect(producer.args[0]):
            producer = producer.args[1]
        # This snapshot is shared with a required matrix operand, rather than
        # retained solely to avoid recomputation. Preserve ordered reductions'
        # existing traversal; this larger path currently supports reassociated
        # exp sums only.
        if (producer.op != 'exp' or producer in driver.materialized or producer in once
                or math.prod(producer.shape) <= 16384
                or any(n.op != 'sum' or dict(n.attrs).get('order') != 'reassociated' for n in group)):
            return None
    elif len(cached) == 1:
        producer, = cached
    else:
        return None
    if not compatible_consumers(driver, group, producer, element_limit=None if uncached else 16384):
        return None
    driver.reserve_materialized(producer)
    begin = driver.workspace_begin(producer)
    body = [replace(begin, attrs={**begin.attrs, 'consumer_column_snapshot': True,
                                 'uncached_fp32_consumer': uncached})]
    for node in group:
        driver.reserve_materialized(node)
        driver.reductions[node] = driver.materialized[node][0] // 4
        body.append(driver.workspace_begin(node))
    length, width = producer.shape
    source = replace(producer)
    outer, panel = [], driver.value('i64')
    col = driver.binary(outer, 'mul', panel, driver.const(outer, driver.lanes))
    pg = driver.emit(outer, 'arm_predicate', 'vpred', driver.binary(outer, 'sub', driver.const(outer, width), col))
    initials = tuple(driver.emit(outer, 'arm_splat', 'vf32', driver.const(outer, reduction_identity(n), 'f32'))
                     for n in group)
    anchor = driver.group_anchor(source)
    invariant = _invariant_cache(driver, source, col, pg, outer)
    def consume(rows, updates, block):
        coordinates = [(row, col) for row in rows]
        values = (driver.group_expressions(source, anchor, coordinates, 1, pg, block, cache=invariant)
                  if anchor is not None and len(rows) > 1 else
                  [driver.vector_expression(source, indices, 1, pg, block, dict(invariant)) for indices in coordinates])
        for indices, value in zip(coordinates, values):
            offset = driver.linear_offset(producer.shape, indices, block, driver.materialized[producer][0] // 4)
            block.append(Instruction('arm_workspace_store', args=(pg, offset, value),
                                    attrs={'consumer_column_snapshot': True}))
            updates = tuple(driver.emit(block, {'sum': 'arm_add', 'max': 'arm_maximum', 'min': 'arm_minimum'}[n.op],
                                        'vf32', pg, acc, value) for n, acc in zip(group, updates))
        return updates
    if length >= 4:
        inner, chunk = [], driver.value('i64')
        first = driver.binary(inner, 'mul', chunk, driver.const(inner, 4))
        rows = [driver.binary(inner, 'add', first, driver.const(inner, i)) for i in range(4)]
        accs, results = [tuple(driver.value('vf32') for _ in group) for _ in range(2)]
        updates = consume(rows, accs, inner)
        outer.append(Instruction('reduce_group', args=updates, attrs={'iv': chunk, 'extent': length // 4,
            'accs': accs, 'results': results, 'initials': initials}, body=inner))
    else:
        results = initials
    if length % 4:
        rows = [driver.const(outer, i) for i in range(length // 4 * 4, length)]
        results = consume(rows, results, outer)
    for node, value in zip(group, results):
        offset = driver.binary(outer, 'add', col, driver.workspace_base(outer, driver.reductions[node] * 4, unit=4))
        outer.append(Instruction('arm_workspace_store', args=(pg, offset, value)))
    body.append(Instruction('for', attrs={'iv': panel, 'extent': (width + driver.lanes - 1) // driver.lanes}, body=outer))
    return body
