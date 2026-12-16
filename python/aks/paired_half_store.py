"""Pair consecutive full half-format vectors inside a checked row."""
from .lowering import Instruction
from .reference_ranges import interval
from .sve_half_memory import store_bits


def pair_write_rows(lowerer, node, shape, coordinates, chunks, *, count, analysis,
                    row_mask, reference):
    width, lanes = shape[-1], lowerer.lanes
    index, values = node.args[2:4]
    span = interval(row_mask, {})
    if (width < 2 * lanes or width > count or index.dtype.value != 'i32'
            or analysis.increment(index, len(index.shape)-1) != 1
            or span is None or span.low != 1 or span.high != 1):
        return None

    # The outer row guard establishes that every lane is active. A global
    # modular increment of one and this row bound also exclude INT32 wrap.
    body = []
    start_coordinates = (*coordinates, lowerer.const(body, 0))
    position = lowerer.broadcast_indices(body, start_coordinates, index.shape)
    origin = lowerer.cast(body, lowerer.expression(index, position, body, {}), 'i64')
    valid = lowerer.emit(body, 'logical_and', 'bool',
        lowerer.emit(body, 'ge', 'bool', origin, lowerer.const(body, 0)),
        lowerer.emit(body, 'le', 'bool', origin, lowerer.const(body, count-width)))

    fast, pair_body = [], []
    pg = lowerer.emit(fast, 'arm_predicate', 'vpred', lowerer.const(fast, lanes))
    pair = lowerer.value('i64')
    column = lowerer.binary(pair_body, 'mul', pair, lowerer.const(pair_body, 2*lanes))
    payloads = []
    for offset in (0, lanes):
        at = column if offset == 0 else lowerer.binary(pair_body, 'add', column,
                                                       lowerer.const(pair_body, offset))
        position = (*coordinates, at)
        shift = len(shape)-len(values.shape)
        payloads.append(store_bits(lowerer, values, position[shift:], len(values.shape)-1,
                                   pg, pair_body))
    pointer = lowerer.binary(pair_body, 'add', origin, column)
    indices = lowerer.emit(pair_body, 'arm_index_i32', 'vi32',
        lowerer.cast(pair_body, pointer, 'i32'), lowerer.const(pair_body, 1, 'i32'))
    pair_body.append(Instruction('reference_vector_write',
        args=(pg, indices, payloads[0], pointer, pg, payloads[1]),
        attrs={'input': reference.slot, 'storage': node.args[1].dtype.value,
               'contiguous': True, 'in_bounds': True, 'origin_in_bounds': True,
               'paired_half': True}))
    pairs = width // (2*lanes)
    fast.append(Instruction('for', attrs={'iv': pair, 'extent': pairs}, body=pair_body))
    body.append(Instruction('if', args=(valid,), body=fast))

    # Emit the existing chunk body only once: it handles the whole row when
    # the bound fails, or only the remaining tail after successful pairs.
    start = lowerer.emit(body, 'select', 'i64', valid,
                         lowerer.const(body, 2*pairs), lowerer.const(body, 0))
    remaining = lowerer.binary(body, 'sub', lowerer.const(body, chunks.attrs['extent']), start)
    tail = lowerer.value('i64')
    tail_body = [Instruction('add', chunks.attrs['iv'], (tail, start)), *chunks.body]
    body.append(Instruction('for', attrs={'iv': tail, 'extent': remaining}, body=tail_body))
    return body
