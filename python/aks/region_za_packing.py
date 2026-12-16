"""Pack contiguous private half-precision views inside their consuming stream."""
from .lowering import Instruction
from .preparation_work import preparation_block


def snapshot(driver, operand, axis):
    compact = driver.compact_operands.get(operand)
    if compact is not None:
        return compact, 'compact_pairs'
    if (operand.dtype.value not in {'f16', 'bf16'} or len(operand.shape) != 2
            or driver.target.sve_bits != driver.target.sme_bits or driver.resident_matrices):
        return None
    extent, reduction = operand.shape[axis], operand.shape[1-axis]
    lanes = driver.target.sme_bits // 32
    if min(extent, reduction) < lanes:
        return None
    value, orientation, converted = operand, axis, False
    while value not in driver.materialized:
        if value.op == 'after' and driver.completed_capture_effect(value.args[0]):
            value = value.args[1]
        elif value.op == 'cast' and not converted and value.dtype == operand.dtype:
            converted = True
            value = value.args[0]
        elif value.op == 'transpose' and len(value.shape) == 2:
            orientation = value.attr('axes')[orientation]
            value = value.args[0]
        elif value.op == 'reshape' and tuple(s for s in value.shape if s != 1) == tuple(
                s for s in value.args[0].shape if s != 1):
            value = value.args[0]
        else:
            return None
    base, storage = driver.materialized[value]
    if (orientation != 0 or storage != 'f32' or value.shape[-2:] != (extent, reduction)
            or any(s != 1 for s in value.shape[:-2])
            or value.dtype.value not in {'f32', 'f16', 'bf16'}
            or not converted and value.dtype != operand.dtype):
        return None
    return base, value.dtype != operand.dtype


@preparation_block
def pack(driver, child, operand, axis, destination, source, convert):
    """Transpose rounded half bits in ZA, padding M and K without public reads."""
    if convert == 'compact_pairs':
        from .consumer_packing import transpose_pairs
        return transpose_pairs(driver, child, operand, destination, source, axis=axis)
    lanes = child.lanes
    extent, reduction = operand.shape[axis], operand.shape[1-axis]
    panel, block, row, column = (driver.value('i64') for _ in range(4))
    body = []
    outer = driver.binary(body, 'mul', panel, driver.const(body, lanes))
    start = driver.binary(body, 'mul', block, driver.const(body, lanes))
    height = driver.minimum(body, driver.const(body, lanes),
                            driver.binary(body, 'sub', driver.const(body, extent), outer))
    width = driver.minimum(body, driver.const(body, lanes),
                           driver.binary(body, 'sub', driver.const(body, reduction), start))
    pk = driver.emit(body, 'arm_predicate', 'vpred', width)
    pg = driver.emit(body, 'arm_full_predicate', 'vpred')
    body.append(Instruction('arm_za_zero'))
    loads = []
    current = driver.binary(loads, 'add', outer, row)
    offset = driver.binary(loads, 'add', driver.binary(loads, 'mul', current,
                            driver.const(loads, reduction)), start)
    offset = driver.binary(loads, 'add', driver.emit(loads, 'idiv', 'i64', source,
                            driver.const(loads, 4)), offset)
    value = driver.emit(loads, 'arm_workspace_load', 'vf32', pk, offset, splat=False)
    if convert:
        value = driver.emit(loads, 'arm_half_round' if operand.dtype.value == 'f16'
                            else 'arm_bfloat_round', 'vf32', pk, value)
    bits = driver.emit(loads, 'arm_half_bits', 'vi32', pk, value, storage=operand.dtype.value)
    loads.append(Instruction('arm_za_write_i32', args=(pk, row, bits), attrs={'tile': 0}))
    body.append(Instruction('for', attrs={'iv': row, 'extent': height}, body=loads))
    stores = []
    first = driver.binary(stores, 'mul', column, driver.const(stores, 2))
    second = driver.binary(stores, 'add', first, driver.const(stores, 1))
    low = driver.emit(stores, 'arm_za_read_vertical_i32', 'vi32', pg, first, tile=0)
    high = driver.emit(stores, 'arm_za_read_vertical_i32', 'vi32', pg, second, tile=0)
    shift = driver.emit(stores, 'arm_splat_i32', 'vi32', driver.const(stores, 16, 'i32'))
    high = driver.emit(stores, 'arm_integer_shift_left', 'vi32', pg, high, shift)
    packed = driver.emit(stores, 'arm_integer_bit_or', 'vi32', pg, low, high)
    group = driver.binary(stores, 'add', driver.emit(stores, 'idiv', 'i64', start,
                            driver.const(stores, 2)), column)
    offset = child.offset(stores, panel, group, driver.const(stores, 0), driver.const(stores, 0), destination)
    offset = driver.emit(stores, 'idiv', 'i64', offset, driver.const(stores, 4))
    stores.append(Instruction('arm_workspace_store_i32', args=(pg, offset, packed)))
    groups = driver.emit(body, 'idiv', 'i64', driver.binary(body, 'add', width,
                            driver.const(body, 1)), driver.const(body, 2))
    body.append(Instruction('for', attrs={'iv': column, 'extent': groups}, body=stores))
    blocks = [Instruction('for', attrs={'iv': block, 'extent': (reduction+lanes-1)//lanes}, body=body)]
    return [Instruction('for', attrs={'iv': panel, 'extent': (extent+lanes-1)//lanes}, body=blocks)]
