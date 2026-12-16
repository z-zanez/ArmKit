"""Bound the live left operand of an ordered FP32 SME contraction."""
from .lowering import Instruction


def _loop(iv, extent, body):
    return Instruction('for', attrs=dict(iv=iv, extent=extent), body=body)


def _offset(d, body, origin, position, step):
    scaled = d.binary(body, 'mul', position, d.const(body, step))
    return d.binary(body, 'add', origin, scaled)


def _remaining(d, body, size, origin, limit):
    return d.minimum(body, d.const(body, limit),
                     d.binary(body, 'sub', d.const(body, size), origin))


def rhs_offset(d, node, indices, body, base, panel):
    """Pack B in the same K-panel, column-tile, vector order as its consumer."""
    k, n = node.shape
    ki, col = indices
    depth = d.schedule._fp32_panel_depth
    panel_id = d.binary(body, 'idiv', ki, d.const(body, depth))
    start = d.binary(body, 'mul', panel_id, d.const(body, depth))
    count = _remaining(d, body, k, start, depth)
    padded_n = (n + panel - 1) // panel * panel
    origin = _offset(d, body, d.workspace_base(body, base * 4, unit=4), start, padded_n)
    group = d.binary(body, 'idiv', col, d.const(body, panel))
    local = d.binary(body, 'sub', ki, start)
    vector = d.binary(body, 'add', d.binary(body, 'mul', group, count), local)
    lane = d.binary(body, 'rem', col, d.const(body, panel))
    return d.binary(body, 'add', _offset(d, body, origin, vector, panel), lane)


def _stage_left_vector(d, a, start, height, pm, base, k0, count, prepare, strided):
    """Emit packed FP32 bits for one row vector and its current K interval."""
    k, lanes = a.shape[1], d.lanes
    leaf, _ = d.view(a)
    # Emit one vector transpose per feature block. The last block can be short.
    vectors, reads, writes = [], [], []
    block, row, kk = (d.value('i64') for _ in range(3))
    local = d.binary(vectors, 'mul', block, d.const(vectors, lanes))
    first = d.binary(vectors, 'add', k0, local)
    width = d.const(vectors, lanes) if k % lanes == 0 else _remaining(d, vectors, k, first, lanes)
    pk = d.emit(vectors, 'arm_predicate', 'vpred', width)
    srcrow = d.binary(reads, 'add', start, row)
    address = d.binary(reads, 'mul', d.view_offset(a, (srcrow, first), reads), d.const(reads, 4))
    words = d.emit(reads, 'arm_source_words', 'vi32', pk, address, input=d.inputs[leaf])
    reads.append(Instruction('arm_za_write_i32', args=(pk, row, words), attrs={'tile': 0}))
    vectors.append(_loop(row, height, reads))
    word = d.emit(writes, 'arm_za_read_vertical_i32', 'vi32', pm, kk, tile=0)
    offset = _offset(d, writes, base, d.binary(writes, 'add', local, kk), lanes)
    writes.append(Instruction('arm_workspace_store_i32', args=(pm, offset, word)))
    vectors.append(_loop(kk, width, writes))
    blocks = d.binary(prepare, 'idiv', d.binary(prepare, 'add', count, d.const(prepare, lanes - 1)), d.const(prepare, lanes))
    prepare.append(_loop(block, blocks, vectors))

    # A sliced/negative-stride view uses its real input strides.
    slow, point = [], []
    kk, row = d.value('i64'), d.value('i64')
    sr = d.binary(point, 'add', start, row)
    sk = d.binary(point, 'add', k0, kk)
    val = d.emit(point, 'load', 'f32', d.view_offset(a, (sr, sk), point), input=d.inputs[leaf])
    pos = d.binary(point, 'add', _offset(d, point, base, kk, lanes), row)
    point.append(Instruction('pack_store', args=(pos, val)))
    slow.append(_loop(row, height, point))
    strided.append(_loop(kk, count, slow))


def lower(d):
    a, b = d.dot.args
    m, n = d.dot.shape
    k, lanes = a.shape[1], d.lanes
    bm, bn, _ = d.schedule.tile
    depth = d.schedule._fp32_panel_depth
    if (not 0 < depth < k or depth % lanes or bm != 4 * lanes or bn != lanes
            or d.output is not d.dot or d.schedule.output_layout != 'contiguous'
            or a.dtype.value != 'f32' or a in d.computed_operands or b in d.computed_operands):
        raise NotImplementedError('row panels require an ordered raw FP32 matrix product')

    left = d.reserve_workspace(bm * depth * 4, pinned=True)
    carry = d.reserve_workspace(bm * n * 4, pinned=True)
    band, phase, columns = [], [], []
    row_id, phase_id, col_id = (d.value('i64') for _ in range(3))
    row0 = d.binary(band, 'mul', row_id, d.const(band, bm))
    k0 = d.binary(phase, 'mul', phase_id, d.const(phase, depth))
    count = d.const(phase, depth) if k % depth == 0 else _remaining(d, phase, k, k0, depth)
    nphases = (k + depth - 1) // depth
    restore = d.binary(phase, 'gt', phase_id, d.const(phase, 0), 'bool')
    last = d.binary(phase, 'eq', phase_id, d.const(phase, nphases - 1), 'bool')
    more = d.binary(phase, 'lt', phase_id, d.const(phase, nphases - 1), 'bool')
    col = d.binary(columns, 'mul', col_id, d.const(columns, bn))
    cols = d.const(columns, bn) if n % bn == 0 else _remaining(d, columns, n, col, bn)
    pn = d.emit(columns, 'arm_predicate', 'vpred', cols)
    contiguous_k = d.direct_view(a, 1, band)
    strided_k = d.emit(band, 'logical_not', 'bool', contiguous_k)
    prepare, strided = [], []
    # Input panel addresses and the corresponding four ZA output slices.
    inputs = []
    tiles = []
    for tile in range(bm // lanes):
        start = d.binary(band, 'add', row0, d.const(band, tile * lanes))
        if m % bm == 0:
            height = d.const(band, lanes)
        else:
            valid = d.binary(band, 'lt', start, d.const(band, m), 'bool')
            height = d.emit(band, 'select', 'i64', valid, _remaining(d, band, m, start, lanes), d.const(band, 0))
        pm = d.emit(band, 'arm_predicate', 'vpred', height)
        base = d.binary(band, 'add', d.workspace_base(band, left, unit=4), d.const(band, tile * depth * lanes))
        inputs.append((base, pm))
        tiles.append((tile, start, height, pm))

        _stage_left_vector(d, a, start, height, pm, base, k0, count, prepare, strided)
    phase.extend((Instruction('if', args=(contiguous_k,), body=prepare),
                  Instruction('if', args=(strided_k,), body=strided)))

    def transfer(reload):
        stage = []
        for tile, _, height, _ in tiles:
            row, ops = d.value('i64'), []
            local = d.binary(ops, 'add', d.const(ops, tile * lanes), row)
            address = d.binary(ops, 'add', _offset(d, ops, d.workspace_base(ops, carry, unit=4), local, n), col)
            if reload:
                value = d.emit(ops, 'arm_workspace_load', 'vf32', pn, address, splat=False)
                ops.append(Instruction('arm_za_write', args=(pn, row, value), attrs={'tile': tile}))
            else:
                value = d.za_row(ops, pn, row, tile)
                ops.append(Instruction('arm_workspace_store', args=(pn, address, value)))
            stage.append(d.za_output_loop(row, height, ops))
        return stage

    columns += [Instruction('arm_za_zero'), Instruction('if', args=(restore,), body=transfer(True))]
    inner, kk = [], d.value('i64')
    right_base, _, panel = d.register_view(b, 1)
    slab_base = _offset(d, phase, d.workspace_base(phase, right_base * 4, unit=4), k0,
                        ((n + panel - 1) // panel) * panel)
    panel_offset = d.binary(columns, 'mul', col_id, count)
    rhs_panel = _offset(d, columns, slab_base, panel_offset, panel)
    rhs = d.emit(inner, 'arm_workspace_load', 'vf32', pn, _offset(d, inner, rhs_panel, kk, panel), splat=False)
    for tile, (base, pm) in enumerate(inputs):
        lhs = d.emit(inner, 'arm_workspace_load', 'vf32', pm, _offset(d, inner, base, kk, lanes), splat=False)
        inner.append(Instruction('arm_mopa', args=(pm, pn, lhs, rhs), attrs={'tile': tile}))
    columns.append(_loop(kk, count, inner))
    finish = []
    for tile, start, height, _ in tiles:
        row, ops = d.value('i64'), []
        absolute = d.binary(ops, 'add', start, row)
        d.output_row(ops, absolute, row, [(tile, col, d.const(ops, True, 'bool'), pn)])
        finish.append(d.za_output_loop(row, height, ops))
    columns.extend((Instruction('if', args=(more,), body=transfer(False)),
                    Instruction('if', args=(last,), body=finish)))
    phase.append(_loop(col_id, (n + bn - 1) // bn, columns))
    band.append(_loop(phase_id, nphases, phase))
    return d.make_program(d.prologue + [_loop(row_id, (m + bm - 1) // bm, band)], d.packing())
