"""Keep complete INT8 packing regions vectorized beside padded boundaries.

The compiler serializes this preparation choice so older artifacts retain
their exact packing representation. No public tuning option is needed.
"""
from dataclasses import replace
from .lowering import Instruction


def select_schedule(kernel, schedule, target):
    """Select by operand geometry on the natively measured vector-width class."""
    if schedule.matrix_engine != 'sme' or target.sve_bits != 512 or target.sme_bits != 512:
        return schedule
    from .region_sme import has_region_products
    # Structured snapshots use their own consumer-directed packing.
    if has_region_products(kernel):
        return schedule
    from .int8_vector_pack import select_schedule as select_vector_pack
    schedule = select_vector_pack(kernel, schedule, target)
    lanes = target.sme_bits // 32
    for node in kernel.nodes:
        if node.op != 'matmul' or node.args[0].dtype.value != 'i8':
            continue
        k = node.args[0].shape[1]
        if type(k) is not int or k < 4:
            continue
        for axis, operand in enumerate(node.args):
            extent = operand.shape[axis]
            if type(extent) is int and extent > 1 and (extent % lanes or k % 4):
                return replace(schedule, _int8_pack_regions=True)
    return schedule


def lower(l, operand, axis, base):
    extent = operand.shape[axis]
    if (l.input_dtype != 'i8' or l.grouped or operand in l.computed_operands
            or extent <= 1 or l.k < 4
            or (extent % l.lanes == 0 and l.k % 4 == 0)):
        return None
    padded = (extent + l.lanes - 1) // l.lanes * l.lanes
    full = l.k // 4

    def region(start, stop, first, last, mode):
        return _region(l, operand, axis, base, start, stop, first, last, mode)

    body = []
    direct_k = l.direct_view(operand, 1 - axis, body)
    # A complete four-byte K group needs no gather or padding. This also
    # handles widths below a full vector without reading neighboring rows.
    copy = region(0, extent, 0, full, 'copy')
    copy += region(extent, padded, 0, full, 'scalar')
    copy += region(0, padded, full, l.groups, 'scalar')
    if l.lanes % 16 == 0 and extent >= 16:
        complete = extent // 16 * 16
        vector = region(0, complete, 0, full, 'vector')
        vector += region(complete, padded, 0, full, 'scalar')
        vector += region(0, padded, full, l.groups, 'scalar')
        direct_outer = l.direct_view(operand, axis, body)
        body.append(Instruction('if', args=(direct_outer,), body=vector))
        not_outer = l.binary(body, 'eq', direct_outer, l.const(body, False, 'bool'), 'bool')
        direct_k = l.binary(body, 'and', not_outer, direct_k, 'bool')
        fallback = l.binary(body, 'and', not_outer,
            l.binary(body, 'eq', direct_k, l.const(body, False, 'bool'), 'bool'), 'bool')
    else:
        fallback = l.binary(body, 'eq', direct_k, l.const(body, False, 'bool'), 'bool')
    body.append(Instruction('if', args=(direct_k,), body=copy))
    body.append(Instruction('if', args=(fallback,), body=l.pack_scalar(operand, axis, base)))
    return body


def _region(l, operand, axis, base, start, stop, first, last, mode):
    if start == stop or first == last:
        return []
    if mode == 'vector' and l.schedule._int8_vector_pack:
        from .int8_vector_pack import region
        prepared = region(l, operand, axis, base, start, stop, first, last)
        if prepared is not None:
            return prepared
    leaf, _ = l.view(operand)
    width = 16 if mode == 'vector' else 1
    outer_iv, group_iv = l.value('i64'), l.value('i64')
    body = []
    outer = l.binary(body, 'add', l.const(body, start),
        l.binary(body, 'mul', outer_iv, l.const(body, width)))
    group = l.binary(body, 'add', group_iv, l.const(body, first))
    reduction = l.binary(body, 'mul', group, l.const(body, 4))
    panel = l.binary(body, 'idiv', outer, l.const(body, l.lanes))
    lane = l.binary(body, 'rem', outer, l.const(body, l.lanes))
    destination = l.offset(body, panel, group, lane, l.const(body, 0), base)

    def index(k):
        return (outer, k) if axis == 0 else (k, outer)

    if mode == 'copy':
        source = l.view_offset(operand, index(reduction), body)
        body.append(Instruction('pack_copy4bytes', args=(destination, source), attrs={'input': l.inputs[leaf]}))
    elif mode == 'vector':
        vectors = []
        for k in range(4):
            source = l.view_offset(operand, index(l.binary(body, 'add', reduction, l.const(body, k))), body)
            vectors.append(l.emit(body, 'pack_load16bytes', 'v16i8', source, input=l.inputs[leaf]))

        def shuffle(a, b, mask):
            return l.emit(body, 'shuffle16bytes', 'v16i8', a, b, mask=mask)

        low = tuple(i for pair in zip(range(8), range(16, 24)) for i in pair)
        for pair, mask in enumerate((low, tuple(i + 8 for i in low))):
            a, b = shuffle(vectors[0], vectors[1], mask), shuffle(vectors[2], vectors[3], mask)
            for half in range(2):
                mask = tuple(i for j in range(half * 8, half * 8 + 8, 2) for i in (j, j + 1, j + 16, j + 17))
                value = shuffle(a, b, mask)
                offset = l.binary(body, 'add', destination, l.const(body, (pair * 2 + half) * 16))
                body.append(Instruction('pack_store16bytes', args=(offset, value)))
    else:
        for k in range(4):
            offset = l.binary(body, 'add', destination, l.const(body, k))
            current = l.binary(body, 'add', reduction, l.const(body, k))
            valid = l.binary(body, 'and',
                l.binary(body, 'lt', outer, l.const(body, operand.shape[axis]), 'bool'),
                l.binary(body, 'lt', current, l.const(body, l.k), 'bool'), 'bool')
            nonzero = []
            value = l.expression(operand, index(current), nonzero, {})
            nonzero.append(Instruction('pack_store', args=(offset, value)))
            body.append(Instruction('if', args=(valid,), body=nonzero))
            invalid = l.binary(body, 'eq', valid, l.const(body, False, 'bool'), 'bool')
            zero = []
            value = l.const(zero, 0, 'i8')
            zero.append(Instruction('pack_store', args=(offset, value)))
            body.append(Instruction('if', args=(invalid,), body=zero))
    body = [Instruction('for', attrs={'iv': group_iv, 'extent': last-first}, body=body)]
    return l.pack_outer_loop(axis, outer_iv, start, stop, width, body)
