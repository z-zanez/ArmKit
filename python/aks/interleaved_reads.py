"""Interleave contiguous half-format rows directly into matrix operand words."""
import math

from .lowering import Instruction


def plan(driver, operand, axis):
    from .masked_bounds import in_bounds
    from .packed_reference_words import plan as word_plan
    if (driver.target.sme_bits != driver.target.sve_bits or len(operand.shape) != 2
            or operand.dtype.value == 'i8'
            or operand.shape[axis] < 2):
        return None
    selected = word_plan(driver, operand, 1-axis)
    if selected is None:
        return None
    read, source, *_ = selected
    if not in_bounds(read.args[2], read.args[-2], math.prod(source.shape)):
        return None
    return selected


def pack(driver, child, operand, axis, destination):
    selected = plan(driver, operand, axis)
    if selected is None:
        return None
    lanes = driver.lanes
    extent, reduction = operand.shape[axis], operand.shape[1-axis]
    panel, group = driver.value('i64'), driver.value('i64')
    outer, body = [], []
    first = driver.binary(outer, 'mul', panel, driver.const(outer, 2*lanes))
    remaining = driver.binary(outer, 'sub', driver.const(outer, extent), first)
    pairs = driver.binary(outer, 'idiv', remaining, driver.const(outer, 2))
    pg = driver.emit(outer, 'arm_predicate', 'vpred', pairs)
    full = driver.emit(outer, 'arm_full_predicate', 'vpred')
    zero = driver.emit(outer, 'arm_splat_i32', 'vi32', driver.const(outer, 0, 'i32'))
    rows = _row_words(driver, selected, axis, first, group, reduction, pg, zero, body)
    for half in range(2):
        packed_panel = driver.binary(body, 'add', driver.binary(body, 'mul', panel,
            driver.const(body, 2)), driver.const(body, half))
        valid = driver.emit(body, 'lt', 'bool', packed_panel, driver.const(body, (extent+lanes-1)//lanes))
        stores = []
        word = driver.emit(stores, 'arm_zip_halfs', 'vi32', *rows, half=half)
        address = child.offset(stores, packed_panel, group, driver.const(stores, 0),
                               driver.const(stores, 0), destination)
        address = driver.emit(stores, 'idiv', 'i64', address, driver.const(stores, 4))
        stores.append(Instruction('arm_workspace_store_i32', args=(full, address, word)))
        body.append(Instruction('if', args=(valid,), body=stores))
    outer.append(Instruction('for', attrs={'iv': group, 'extent': (reduction+1)//2}, body=body))
    panels = [Instruction('for', attrs={'iv': panel, 'extent': (extent+2*lanes-1)//(2*lanes)}, body=outer)]
    if extent % 2:
        # The final column and its left neighbor form one in-bounds word.
        # Extract its upper half from each reduction row. A one-lane store
        # replaces the zero left by the pairs loop, including at panel edges.
        tail = []
        last_group = driver.value('i64')
        one = driver.emit(tail, 'arm_predicate', 'vpred', driver.const(tail, 1))
        empty = driver.emit(tail, 'arm_splat_i32', 'vi32', driver.const(tail, 0, 'i32'))
        low, high = _row_words(driver, selected, axis, driver.const(tail, extent-2),
                               last_group, reduction, one, empty, tail)
        low = driver.emit(tail, 'arm_shift_right_i32', 'vi32', one, low, bits=16)
        low_mask = driver.emit(tail, 'arm_splat_i32', 'vi32', driver.const(tail, 65535, 'i32'))
        high_mask = driver.emit(tail, 'arm_splat_i32', 'vi32', driver.const(tail, -65536, 'i32'))
        low = driver.emit(tail, 'arm_integer_bit_and', 'vi32', one, low, low_mask)
        high = driver.emit(tail, 'arm_integer_bit_and', 'vi32', one, high, high_mask)
        word = driver.emit(tail, 'arm_integer_bit_or', 'vi32', one, low, high)
        tile, lane = divmod(extent-1, lanes)
        address = child.offset(tail, driver.const(tail, tile), last_group,
                               driver.const(tail, lane), driver.const(tail, 0), destination)
        offset = driver.emit(tail, 'idiv', 'i64', address, driver.const(tail, 4))
        tail.append(Instruction('arm_workspace_store_i32', args=(one, offset, word)))
        panels.append(Instruction('for', attrs={'iv': last_group, 'extent': (reduction+1)//2}, body=tail))
    return panels


def _row_words(driver, selected, axis, first, group, reduction, pg, zero, body):
    read, source, mapping, _ = selected
    start = driver.binary(body, 'mul', group, driver.const(body, 2))
    rows = []
    for term in range(2):
        current = driver.binary(body, 'add', start, driver.const(body, term))
        valid = driver.emit(body, 'lt', 'bool', current, driver.const(body, reduction))
        row_body, active_body = [], []
        logical = (first, current) if axis == 0 else (current, first)
        coordinates = tuple(driver.const(row_body, 0) if i is None else logical[i] for i in mapping)
        mask = read.args[-2]
        active = driver.expression(mask, driver.broadcast_indices(row_body, coordinates, mask.shape), row_body, {})
        index_node = read.args[2]
        origin = driver.expression(index_node,
            driver.broadcast_indices(active_body, coordinates, index_node.shape), active_body, {})
        index = driver.emit(active_body, 'arm_index_i32', 'vi32', origin, driver.const(active_body, 2, 'i32'))
        origin = driver.cast(active_body, origin, 'i64')
        loaded, masked, result = (driver.value('vi32') for _ in range(3))
        active_body.append(Instruction('reference_vector_read', loaded, (pg, index, zero, origin),
            {'input': driver.buffer_refs[source].slot, 'storage': read.dtype.value, 'packed_pair': True,
             'contiguous': True, 'origin_in_bounds': True, 'in_bounds': True}))
        row_body.append(Instruction('if_value', masked, (active, loaded, zero), body=active_body))
        body.append(Instruction('if_value', result, (valid, masked, zero), body=row_body))
        rows.append(result)
    return rows
