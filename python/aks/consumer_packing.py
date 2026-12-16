"""Retain private half-format operands during their first row consumer."""
from contextlib import contextmanager
from dataclasses import replace
import math

from .lowering import Instruction


def _same_rows(source, target):
    return (len(source) >= 2 and len(target) >= 2
            and all(type(n) is int and n > 0 for n in (*source, *target))
            and source[-1] == target[-1]
            and math.prod(source[:-1]) == math.prod(target[:-1]))


def select_operands(driver, group, producer, *, excluded=()):
    if (not hasattr(driver, 'compact_operands') or driver.resident_matrices
            or producer in driver.packing_outputs):
        return None

    def unwrap(node):
        while node.op == 'after' and driver.completed_capture_effect(node.args[0]):
            node = node.args[1]
        return node

    shape = producer.shape
    if (driver.target.sme_bits != driver.target.sve_bits or len(shape) < 2
            or not all(type(n) is int and n > 0 for n in shape)
            or shape[-1] < 2
            or not all(n.op in {'sum', 'min', 'max'} and unwrap(n.args[0]) is producer
                       and n.attr('axis') == len(shape)-1 for n in group)):
        return None
    # Matrix epilogues write dense rows; only row consumers provide odd padding.
    if not group and shape[-1] % 2:
        return None
    users = driver.packing_consumers
    pending, visited, operands, casts = [(producer, 0)], set(), [], set()
    while pending:
        value, orientation = pending.pop()
        if (value, orientation) in visited:
            continue
        visited.add((value, orientation))
        if value in excluded or value in driver.packing_outputs or not users.get(value):
            return None
        for user in users[value]:
            if (user.op == 'after' and user.args[1] is value
                    and driver.completed_capture_effect(user.args[0])):
                pending.append((user, orientation))
            elif (user.op == 'reshape' and value.dtype.value in {'f32', 'bf16', 'f16'}
                    and orientation == 0 and _same_rows(value.shape, user.shape)):
                pending.append((user, orientation))
            elif (user.op == 'transpose' and value.dtype.value in {'f32', 'bf16', 'f16'}
                    and len(value.shape) == 2 and user.attr('axes') == (1, 0)):
                pending.append((user, 1-orientation))
            elif user.op == 'cast' and value.dtype.value == 'f32' and user.dtype.value in {'bf16', 'f16'}:
                casts.add(user)
                pending.append((user, orientation))
            elif user in group and value.dtype.value == 'f32':
                continue
            elif (user.op == 'matmul' and value.dtype.value in {'bf16', 'f16'}
                    and user.args[orientation] is value
                    and user.args[1-orientation] is not value):
                if value in driver.packing_once or value in driver.packed_read_operands:
                    return None
                operands.append(value)
            else:
                return None
    if len(casts) != 1 or not operands:
        return None
    return tuple(dict.fromkeys(operands))


def uncached_producer(driver, group, *, once=()):
    """Admit a closed row consumer by its physical half-format footprint."""
    if not group or not driver.region_vectorize or any(n in once for n in group):
        return None
    if not all(n.op in {'sum', 'min', 'max'} for n in group):
        return None
    value = group[0].args[0]
    while value.op == 'after' and driver.completed_capture_effect(value.args[0]):
        value = value.args[1]
    from .region_reuse import _COSTLY
    if (value.op not in _COSTLY or value.dtype.value != 'f32' or len(value.shape) < 2
            or value in once or value in driver.materialized
            or math.prod(value.shape) <= 16384):
        return None
    size = math.prod(value.shape[:-1]) * ((value.shape[-1]+1)//2*2) * 2
    if (size+63)//64*64 > 65536:
        return None
    operands = select_operands(driver, group, value)
    if not operands:
        return None
    return value


@contextmanager
def compact_producers(driver, group, cached, body):
    selected = {value: select_operands(driver, group, value) for value in cached}
    selected = {value: operands for value, operands in selected.items() if operands is not None}
    if not selected:
        yield
        return
    plans = {value: (operands, driver.reserve_workspace(
                 math.prod(value.shape[:-1]) * ((value.shape[-1]+1)//2*2) * 2))
             for value, operands in selected.items()}
    body.extend(Instruction('workspace_begin', attrs={'buffer': slot}) for _, slot in plans.values())
    previous = driver.compact_filling
    driver.compact_filling = plans
    try:
        yield
        for operands, slot in plans.values():
            for operand in operands:
                driver.compact_operands[operand] = slot
    finally:
        driver.compact_filling = previous


def fill_compact(driver, producer, indices, axis, predicate, body, cache):
    plan = getattr(driver, 'compact_filling', {}).get(producer)
    if plan is None:
        return None
    operands, slot = plan
    operand = operands[0]
    if axis != len(producer.shape)-1:
        raise ValueError('compact producer requires a complete row scan')
    value = driver.vector_expression(replace(producer), indices, axis, predicate, body, cache)
    # The reduction consumes unrounded FP32; only its separate matrix use rounds.
    rounded = driver.emit(body, 'arm_bfloat_round' if operand.dtype.value == 'bf16'
                          else 'arm_half_round', 'vf32', predicate, value)
    bits = driver.emit(body, 'arm_half_bits', 'vi32', predicate, rounded, storage=operand.dtype.value)
    if producer.shape[-1] % 2:
        # A private zero half completes the last packed word of each row.
        stride = producer.shape[-1] + 1
        row = driver.linear_offset(producer.shape[:-1], indices[:-1], body)
        offset = driver.binary(body, 'add', driver.binary(body, 'mul', row,
                               driver.const(body, stride)), indices[-1])
        count = driver.minimum(body, driver.const(body, driver.lanes),
                               driver.binary(body, 'sub', driver.const(body, stride), indices[-1]))
        stored = driver.emit(body, 'arm_predicate', 'vpred', count)
        zero = driver.emit(body, 'arm_splat_i32', 'vi32', driver.const(body, 0, 'i32'))
        bits = driver.emit(body, 'arm_integer_select', 'vi32', stored, predicate, bits, zero)
        predicate = stored
    else:
        offset = driver.linear_offset(producer.shape, indices, body)
    base = driver.workspace_base(body, slot)
    offset = driver.binary(body, 'add', offset, driver.emit(body, 'idiv', 'i64', base, driver.const(body, 2)))
    body.append(Instruction('arm_workspace_store_half_bits', args=(predicate, offset, bits)))
    return value


def transpose_pairs(driver, child, operand, destination, source, *, axis=0):
    """Convert dense half pairs to the consumer layout within its ZA lifetime."""
    lanes = child.lanes
    rows, groups = operand.shape[axis], (operand.shape[1-axis] + 1) // 2
    panel, block, row, column = (driver.value('i64') for _ in range(4))
    body = []
    outer = driver.binary(body, 'mul', panel, driver.const(body, lanes))
    first = driver.binary(body, 'mul', block, driver.const(body, lanes))
    width = driver.minimum(body, driver.const(body, lanes),
                           driver.binary(body, 'sub', driver.const(body, groups), first))
    pg = driver.emit(body, 'arm_full_predicate', 'vpred')
    pk = driver.emit(body, 'arm_predicate', 'vpred', width)
    height = lanes
    if rows % lanes:
        height = driver.minimum(body, driver.const(body, lanes),
                                driver.binary(body, 'sub', driver.const(body, rows), outer))
        # Unwritten tail rows become zero padding in the packed operand.
        body.append(Instruction('arm_za_zero'))
    loads = []
    current = driver.binary(loads, 'add', outer, row)
    offset = driver.binary(loads, 'add', driver.binary(loads, 'mul', current,
                           driver.const(loads, groups)), first)
    offset = driver.binary(loads, 'add', offset,
                           driver.emit(loads, 'idiv', 'i64', source, driver.const(loads, 4)))
    words = driver.emit(loads, 'arm_workspace_load_i32', 'vi32', pk, offset, splat=False)
    loads.append(Instruction('arm_za_write_i32', args=(pk, row, words), attrs={'tile': 0}))
    body.append(Instruction('for', attrs={'iv': row, 'extent': height}, body=loads))
    stores = []
    words = driver.emit(stores, 'arm_za_read_vertical_i32', 'vi32', pg, column, tile=0)
    group = driver.binary(stores, 'add', first, column)
    offset = child.offset(stores, panel, group, driver.const(stores, 0), driver.const(stores, 0), destination)
    offset = driver.emit(stores, 'idiv', 'i64', offset, driver.const(stores, 4))
    stores.append(Instruction('arm_workspace_store_i32', args=(pg, offset, words)))
    body.append(Instruction('for', attrs={'iv': column, 'extent': width}, body=stores))
    inner = [Instruction('for', attrs={'iv': block, 'extent': (groups + lanes - 1) // lanes}, body=body)]
    return [Instruction('for', attrs={'iv': panel, 'extent': (rows + lanes - 1) // lanes}, body=inner)]
