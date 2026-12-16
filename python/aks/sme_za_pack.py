"""Bitwise full-vector transposition for K-contiguous halfword operands."""

from .lowering import Instruction


def fp32_view(l, operand, axis, base, order, panel, fallback):
    """Transpose FP32 bits into the existing vector-view ABI, including tails."""
    destination = []
    folded = operand.op == 'reshape'
    widen = operand.op == 'cast'
    source_view = operand.args[0] if widen else operand
    if folded:
        from .reshape_vectors import dense_suffix
        leaf = operand.args[0]
        contiguous = dense_suffix(l, leaf, 1, destination)
    else:
        leaf, _ = l.view(source_view)
        contiguous = l.direct_view(source_view, 1 - axis, destination)
    other = l.binary(destination, 'eq', contiguous, l.const(destination, False, 'bool'), 'bool')
    outer_iv, group_iv, row, column = (l.value('i64') for _ in range(4))
    body = []
    outer = l.binary(body, 'mul', outer_iv, l.const(body, l.lanes))
    group = l.binary(body, 'mul', group_iv, l.const(body, l.lanes))
    extent, reduction = operand.shape[axis], operand.shape[1 - axis]
    if l.schedule._hybrid_fp32 and operand is l.dot.args[0] and axis == 0:
        # Hybrid tail rows use scalar source loads, never the packed A panel.
        extent = extent // l.lanes * l.lanes
    height = l.minimum(body, l.const(body, l.lanes),
                       l.binary(body, 'sub', l.const(body, extent), outer))
    width = l.minimum(body, l.const(body, l.lanes),
                      l.binary(body, 'sub', l.const(body, reduction), group))
    pm = l.emit(body, 'arm_predicate', 'vpred', height)
    pk = l.emit(body, 'arm_predicate', 'vpred', width)
    loads = []
    current = l.binary(loads, 'add', outer, row)
    indices = (current, group) if axis == 0 else (group, current)
    if folded:
        start = l.binary(loads, 'mul', current, l.view_stride(leaf, 0, loads))
        address = l.binary(loads, 'add', start, group)
    else:
        address = l.view_offset(source_view, indices, loads)
    if widen:
        lanes = l.emit(loads, 'arm_index_i32', 'vi32', l.const(loads, 0, 'i32'), l.const(loads, 1, 'i32'))
        zero = l.emit(loads, 'arm_splat', 'vf32', l.const(loads, 0, 'f32'))
        value = l.emit(loads, 'arm_gather', 'vf32', pk, lanes, zero, l.const(loads, 1), address,
                       input=l.inputs[leaf], storage=source_view.dtype.value, index_extent=l.lanes,
                       affine_view=True, unit_stride=True)
        words = l.emit(loads, 'arm_reinterpret_i32', 'vi32', value)
    else:
        source = l.binary(loads, 'mul', address, l.const(loads, 4))
        words = l.emit(loads, 'arm_source_words', 'vi32', pk, source, input=l.inputs[leaf])
    loads.append(Instruction('arm_za_write_i32', args=(pk, row, words), attrs={'tile': 0}))
    body.append(Instruction('for', attrs={'iv': row, 'extent': height}, body=loads))
    stores = []
    words = l.emit(stores, 'arm_za_read_vertical_i32', 'vi32', pm, column, tile=0)
    current = l.binary(stores, 'add', group, column)
    indices = (outer, current) if axis == 0 else (current, outer)
    offset = l.packed_offset(operand, indices, stores, base, order, panel)
    stores.append(Instruction('arm_workspace_store_i32', args=(pm, offset, words)))
    body.append(Instruction('for', attrs={'iv': column, 'extent': width}, body=stores))
    groups = [Instruction('for', attrs={'iv': group_iv, 'extent': (reduction + l.lanes - 1) // l.lanes}, body=body)]
    loops = [Instruction('for', attrs={'iv': outer_iv, 'extent': (extent + l.lanes - 1) // l.lanes}, body=groups)]
    destination.append(Instruction('if', args=(contiguous,), body=[Instruction('arm_stream', body=loops)]))
    destination.append(Instruction('if', args=(other,), body=fallback))
    return destination


def transpose_words(l, operand, axis, base, start, stop, first, last):
    leaf, _ = l.view(operand)
    outer_iv, group_iv, row, column = (l.value('i64') for _ in range(4))
    body = []
    outer = l.binary(body, 'add', l.const(body, start),
                     l.binary(body, 'mul', outer_iv, l.const(body, l.lanes)))
    group = l.binary(body, 'add', l.const(body, first),
                     l.binary(body, 'mul', group_iv, l.const(body, l.lanes)))
    reduction = l.binary(body, 'mul', group, l.const(body, 2))
    pg = l.emit(body, 'arm_full_predicate', 'vpred')
    loads = []
    index = l.binary(loads, 'add', outer, row)
    indices = (index, reduction) if axis == 0 else (reduction, index)
    source = l.binary(loads, 'mul', l.view_offset(operand, indices, loads), l.const(loads, 2))
    words = l.emit(loads, 'arm_source_words', 'vi32', pg, source, input=l.inputs[leaf])
    loads.append(Instruction('arm_za_write_i32', args=(pg, row, words), attrs={'tile': 0}))
    body.append(Instruction('for', attrs={'iv': row, 'extent': l.lanes}, body=loads))
    stores = []
    value = l.emit(stores, 'arm_za_read_vertical_i32', 'vi32', pg, column, tile=0)
    panel = l.binary(stores, 'idiv', outer, l.const(stores, l.lanes))
    current = l.binary(stores, 'add', group, column)
    destination = l.offset(stores, panel, current, l.const(stores, 0), l.const(stores, 0), base)
    destination = l.binary(stores, 'idiv', destination, l.const(stores, 4))
    stores.append(Instruction('arm_workspace_store_i32', args=(pg, destination, value)))
    body.append(Instruction('for', attrs={'iv': column, 'extent': l.lanes}, body=stores))
    loops = [Instruction('for', attrs={'iv': group_iv, 'extent': (last - first) // l.lanes}, body=body)]
    loops = l.pack_outer_loop(axis, outer_iv, start, stop, l.lanes, loops)
    args = (l.panel_origin,) if axis == l.panel_axis and l.panel_width else ()
    return [Instruction('arm_stream', args=args, body=loops)]
