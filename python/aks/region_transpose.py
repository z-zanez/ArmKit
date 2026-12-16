"""Transpose private FP32 snapshots with bounded ZA tiles."""
import math

from .lowering import Instruction
from .packing_tiles import rectangular_tiles


def consumer_panel_width(driver, destination):
    """An unobservable transpose may write consecutive vectors in RHS panel order."""
    if (not driver.automatic_blocks or not getattr(driver, 'transpose_panels_enabled', True)
            or driver.block_plan is None or driver.block_plan.policy.reuse != 'auto'
            or destination in driver.packing_outputs or destination in driver.fp32_panel_operands):
        return None
    users = driver.packing_consumers.get(destination, ())
    lanes = driver.target.sme_bits // 32
    width = 2 * lanes
    if (not lanes or destination.shape[1] <= width or destination.shape[1] % width
            or not users or not all(node.op == 'matmul' and node.args[1] is destination
            and node.args[0] is not destination and node.shape[0] >= 2 * lanes for node in users)):
        return None
    return width


def lower(driver, source, destination):
    if (not driver.region_vectorize or driver.resident_matrices
            or source.op != 'transpose' or source.dtype.value != 'f32'
            or len(source.shape) != 2 or source.attr('axes') != (1, 0)
            or source.shape != destination.shape
            or driver.target.sve_bits != driver.target.sme_bits):
        return None
    lanes = driver.target.sme_bits // 32
    if min(source.shape) < lanes or math.prod(source.shape) < 4 * lanes * lanes:
        return None
    value = source.args[0]
    while value not in driver.materialized:
        if value.op == 'after' and driver.completed_capture_effect(value.args[0]):
            value = value.args[1]
        elif value.op == 'reshape' and tuple(s for s in value.shape if s != 1) == tuple(
                s for s in value.args[0].shape if s != 1):
            value = value.args[0]
        else:
            return None
    origin, storage = driver.materialized[value]
    target, target_storage = driver.materialized[destination]
    if (storage != 'f32' or target_storage != 'f32' or value.dtype.value != 'f32'
            or origin == target):
        return None
    body = [driver.workspace_begin(destination)]
    src = driver.workspace_base(body, origin)
    dst = driver.workspace_base(body, target)
    width = consumer_panel_width(driver, destination)
    if width is not None:
        from .lowering_decisions import record
        record(driver, 'transposed_rhs_panel', destination)
        driver.fp32_panel_operands[destination] = target, width
    return body + transpose_addresses(driver, source.shape, src, dst, panel_width=width)


def transpose_addresses(driver, shape, src, dst, *, panel_width=None):
    """Transpose an addressed private matrix; shape is the destination shape."""
    lanes = driver.target.sme_bits // 32
    if max(shape) < lanes:
        return transpose_vectors(driver, shape, src, dst)
    region = []

    def tile(block, starts, extents):
        row, col = starts[0], starts[1]
        height, width = extents[0], extents[1]
        pw = driver.emit(block, 'arm_predicate', 'vpred', driver.const(block, width))
        c = driver.value('i64')
        loads = []
        current = driver.binary(loads, 'add', col, c)
        source_row = driver.binary(loads, 'mul', current, driver.const(loads, shape[0]))
        exports = {}
        # All four .s tiles visit neighboring source columns in the same row.
        for index in range((height + lanes - 1) // lanes):
            count = min(lanes, height - index * lanes)
            start = driver.binary(block, 'add', row, driver.const(block, index * lanes))
            ph = driver.emit(block, 'arm_predicate', 'vpred', driver.const(block, count))
            offset = driver.binary(loads, 'add', source_row, start)
            offset = driver.binary(loads, 'add', driver.emit(loads, 'idiv', 'i64', src,
                driver.const(loads, 4)), offset)
            loads.append(Instruction('arm_za_workspace_load_horizontal',
                                     args=(ph, offset, c), attrs={'tile': index}))
            # Equal-height tiles share one export traversal. A partial tile
            # retains its own bound, so no unwritten ZA rows are exported.
            if count not in exports:
                exports[count] = (driver.value('i64'), [])
            r, stores = exports[count]
            current_row = driver.binary(stores, 'add', start, r)
            if panel_width is None:
                offset = driver.binary(stores, 'add', driver.binary(stores, 'mul', current_row,
                    driver.const(stores, shape[1])), col)
            else:
                from .fp32_panel_reads import panel_offset
                offset = panel_offset(driver, stores, driver.const(stores, 0), shape[0],
                                      panel_width, current_row, col)
            offset = driver.binary(stores, 'add', driver.emit(stores, 'idiv', 'i64', dst,
                driver.const(stores, 4)), offset)
            stores.append(Instruction('arm_za_workspace_store_vertical',
                                      args=(pw, offset, r), attrs={'tile': index}))
        block.append(Instruction('for', attrs={'iv': c, 'extent': width, 'unroll': False}, body=loads))
        block.extend(Instruction('for', attrs={'iv': r, 'extent': count, 'unroll': False},
                                 body=stores) for count, (r, stores) in exports.items())

    rectangular_tiles(driver, shape, (4 * lanes, lanes), (0, 1), region, tile)
    return [Instruction('arm_stream', args=(src, dst),
                        attrs={'private_transpose': True}, body=region)]


def transpose_vectors(driver, shape, src, dst):
    """Keep sub-vector matrices in the ordinary SVE driver."""
    body, row = [], driver.value('i64')
    pg = driver.emit(body, 'arm_predicate', 'vpred', driver.const(body, shape[1]))
    index = driver.emit(body, 'arm_index_i32', 'vi32', driver.cast(body, row, 'i32'),
                        driver.const(body, shape[0], 'i32'))
    zero = driver.emit(body, 'arm_splat', 'vf32', driver.const(body, 0, 'f32'))
    value = driver.emit(body, 'arm_gather', 'vf32', pg, index, zero,
                        driver.const(body, 1), src, dynamic_workspace=True,
                        memory_storage='f32', storage='f32')
    offset = driver.binary(body, 'add', driver.emit(body, 'idiv', 'i64', dst,
        driver.const(body, 4)), driver.binary(body, 'mul', row, driver.const(body, shape[1])))
    body.append(Instruction('arm_workspace_store', args=(pg, offset, value)))
    return [Instruction('for', attrs={'iv': row, 'extent': shape[0],
                                     'private_vector_transpose': True}, body=body)]
