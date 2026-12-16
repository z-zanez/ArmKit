"""Compose padded window coordinates down to a single strided input read."""

from .lowering import Instruction


def materialize_reshape(driver):
    """Write runs that stay in one source row and one destination row."""
    import math
    from .vector_domain import axis
    if len(driver.kernel.outputs) != 1 or driver.materialized:
        return None
    out = driver.kernel.outputs[0]
    if out.op != 'reshape' or out.dtype.value != 'f32' or math.prod(out.shape) <= 1:
        return None
    source = out.args[0]
    source_axis, dest_axis = axis(source.shape), axis(out.shape)
    width = math.gcd(source.shape[source_axis], out.shape[dest_axis])
    if width < 2:
        return None
    access = _window_access(driver, source, source_axis)
    if access is None:
        return None
    row, chunk = driver.value('i64'), driver.value('i64')
    rows, vectors = [], []
    outer = []
    # Visit all consumers of a short input band before moving on. For
    # interleaved records, stepping through the complete spatial plane per
    # field would reload the same cache lines for every channel and tap.
    leaf, varying, steps = access
    stripe = (varying is not None and varying < len(leaf.shape)-1
              and math.prod(leaf.shape[varying+1:]) >= driver.lanes
              and width == source.shape[source_axis] and width >= 2
              and len(out.shape) == 2 and out.shape[-1] % width == 0
              and out.shape[-1] > width and out.shape[0] > 1)
    if stripe:
        shifted = _shared_runs(driver, access, source, source_axis, out)
        if shifted is not None:
            return shifted
        band = driver.value('i64')
        linear_row = driver.binary(rows, 'add', band, driver.binary(
            rows, 'mul', row, driver.const(rows, out.shape[-1] // width)))
    else:
        linear_row = row
    start = driver.binary(rows, 'mul', linear_row, driver.const(rows, width))
    column = driver.binary(vectors, 'mul', chunk, driver.const(vectors, driver.lanes))
    flat = driver.binary(vectors, 'add', start, column)
    remaining = driver.binary(vectors, 'sub', driver.const(vectors, width), column)
    pg = driver.emit(vectors, 'arm_predicate', 'vpred', remaining)
    if stripe:
        prefix = driver.unravel(source.shape[:source_axis], linear_row, rows)
        indices = prefix + (column,) + (driver.const(rows, 0),) * (len(source.shape)-source_axis-1)
    else:
        indices = driver.unravel(source.shape, flat, vectors)
    value = _read(driver, access, indices, pg, vectors)
    if stripe:
        origin = driver.binary(outer, 'mul', band, driver.const(outer, width))
        dest = (row, driver.binary(vectors, 'add', origin, column))
    else:
        dest = driver.unravel(out.shape, flat, vectors)
    address = driver.output_offset(out.shape, dest, vectors)
    vectors.append(Instruction('arm_store', args=(pg, address, value),
                               attrs={'output': 0, 'vector_axis': dest_axis}))
    rows.append(Instruction('for', attrs={'iv': chunk, 'extent': (width + driver.lanes - 1) // driver.lanes},
                            body=vectors))
    if stripe:
        outer.append(Instruction('for', attrs={'iv': row, 'extent': out.shape[0]}, body=rows))
        return driver.make_program([Instruction('for', attrs={'iv': band, 'extent': out.shape[1] // width},
                                                body=outer)], workspace_bytes=0)
    return driver.make_program([Instruction('for', attrs={'iv': row, 'extent': math.prod(out.shape) // width},
                                            body=rows)], workspace_bytes=0)


def _shared_runs(d, access, source, axis, out, packed=None):
    """Build adjacent shifted rows from two predicated input vectors."""
    import math
    coords = list(range(len(source.shape)))
    for kind, data in access[2]:
        if kind == 'transpose':
            coords = [coords[data.index(i)] for i in range(len(data))]
        elif kind == 'reshape':
            mapping, rank = data
            coords = [coords[mapping[i]] if i in mapping else None for i in range(rank)]
        else:
            window, selected, varying, step, extent = data
            tap = coords[-1]
            if not varying or step != 1 or tap is None or coords[selected] != axis:
                return None
            break
    else:
        return None
    width, taps = source.shape[axis], source.shape[tap]
    distance = window.attr('dilation')
    if (tap >= axis or math.prod(source.shape[:tap+1]) != out.shape[0]
            or taps <= 2 or (taps-1)*distance >= d.lanes or taps > 8
            or width + 2*d.lanes >= 2**31):
        return None

    outer, rows, chunks = [], [], []
    band, group, chunk = (d.value('i64') for _ in range(3))
    bands = out.shape[1] // width
    origin = d.binary(outer, 'mul', band, d.const(outer, width))
    row = d.binary(rows, 'mul', group, d.const(rows, taps))
    # The row prefix and spatial band are independent mixed-radix numbers.
    # Decode the band once, outside the loop over all shifted rows.
    prefix = (d.unravel(source.shape[:tap], group, rows) + (d.const(rows, 0),)
              + d.unravel(source.shape[tap+1:axis], band, outer))
    suffix = (d.const(rows, 0),) * (len(source.shape)-axis-1)
    full = d.emit(rows, 'arm_full_predicate', 'vpred')
    col = d.binary(chunks, 'mul', chunk, d.const(chunks, d.lanes))
    dest = d.binary(chunks, 'add', origin, col)
    active = d.emit(chunks, 'arm_predicate', 'vpred',
                    d.binary(chunks, 'sub', d.const(chunks, width), col))
    # Padding is applied on the input before shifting. The output mask
    # cannot be used for these reads because a later tap may need its halo.
    hi = d.binary(chunks, 'add', col, d.const(chunks, d.lanes))
    if width > d.lanes:
        initial = _read(d, access, prefix + (d.const(rows, 0),) + suffix, full, rows)
        first = d.value('vf32')
    else:
        first = _read(d, access, prefix + (col,) + suffix, full, chunks)
    # When the complete halo fits in the first vector, the wrapped lanes
    # of EXT are all inactive at the store.
    second = (first if width + (taps - 1) * distance <= d.lanes else
              _read(d, access, prefix + (hi,) + suffix, full, chunks))
    for i in range(taps):
        value = first if i == 0 else d.emit(chunks, 'arm_ext_f32', 'vf32', first, second,
                                            shift=i*distance)
        at = d.binary(rows, 'add', row, d.const(rows, i))
        if packed is not None:
            _panel_store(d, chunks, out, at, dest, width, active, value, packed)
            continue
        address = d.output_offset(out.shape, (at, dest), chunks)
        chunks.append(Instruction('arm_store', args=(active, address, value),
                                  attrs={'output': 0, 'vector_axis': 1}))
    if width > d.lanes:
        # The right halo becomes the left vector of the next chunk.
        rows.append(Instruction('reduce', d.value('vf32'), (second,), {
            'iv': chunk, 'extent': (width+d.lanes-1)//d.lanes, 'acc': first, 'initial': initial}, chunks))
    else:
        rows.append(Instruction('for', attrs={'iv': chunk, 'extent': 1}, body=chunks))
    outer.append(Instruction('for', attrs={'iv': group, 'extent': out.shape[0]//taps}, body=rows))
    if packed is not None:
        return [Instruction('for', attrs={'iv': band, 'extent': bands}, body=outer)]
    return d.make_program([Instruction('for', attrs={'iv': band, 'extent': bands}, body=outer)],
                          workspace_bytes=0)


def lower(driver, node, indices, axis, predicate, body):
    access = _window_access(driver, node, axis)
    return None if access is None else _read(driver, access, indices, predicate, body)


def _window_access(driver, node, axis):
    from .sve_reduction import unit_reshape_axes
    if axis < 0 or node.dtype.value != 'f32' or driver.schedule.matrix_engine != 'sve':
        return None
    source = node
    steps = []
    varying_window = False
    while source not in driver.materialized and source not in driver.region_values:
        if source.op == 'input':
            break
        if source.op == 'window':
            selected = source.attr('axis')
            varying = axis in (selected, len(source.shape)-1)
            step = source.attr('stride') if axis == selected else source.attr('dilation')
            extent = source.args[0].shape[selected]
            maximum = ((source.shape[selected]-1) * source.attr('stride')
                       + (source.shape[-1]-1) * source.attr('dilation'))
            if (not extent or varying and (varying_window or extent >= 2**31
                    or source.attr('padding')[0] >= 2**31
                    or maximum + driver.lanes * step >= 2**31)):
                return None
            if varying:
                varying_window = True
                axis = selected
            steps.append(('window', (source, selected, varying, step, extent)))
        elif source.op == 'reshape':
            mapping = unit_reshape_axes(source.args[0].shape, source.shape)
            if mapping is None:
                return None
            if axis is not None:
                if axis not in mapping.values() and not varying_window:
                    return None
                # After masking a singleton window dimension, live lanes all
                # address position zero even if the reshape removes that axis.
                axis = next((i for i, j in mapping.items() if j == axis), None)
            steps.append(('reshape', (mapping, len(source.args[0].shape))))
        elif source.op == 'transpose':
            axes = source.attr('axes')
            if axis is not None:
                axis = axes[axis]
            steps.append(('transpose', axes))
        elif source.op != 'cast' or source.dtype.value != 'f32':
            return None
        source = source.args[0]
    if (not varying_window or source not in driver.inputs or source in driver.materialized
            or source in driver.region_values or source.dtype.value not in
            {'f32', 'f16', 'bf16', 'i8', 'u8', 'i32'}):
        return None

    return source, axis, steps


def _read(driver, access, indices, predicate, body, *, dense=False, constants=None, fields=False):
    source, axis, steps = access
    coords = list(indices)
    active = predicate
    field = None
    zero = driver.const(body, 0)
    for kind, data in steps:
        if kind == 'reshape':
            mapping, rank = data
            coords = [coords[mapping[i]] if i in mapping else zero for i in range(rank)]
        elif kind == 'transpose':
            coords = [coords[data.index(i)] for i in range(len(data))]
        else:
            window, selected, varying, step, extent = data
            tap = coords.pop()
            start = driver.binary(body, 'mul', coords[selected], driver.const(body, window.attr('stride')))
            delta = driver.binary(body, 'mul', tap, driver.const(body, window.attr('dilation')))
            start = driver.binary(body, 'sub', driver.binary(body, 'add', start, delta),
                                  driver.const(body, window.attr('padding')[0]))
            if varying and not fields:
                first, increment, bound = start, step, extent
                # Every live element of an even-length contiguous row has a
                # valid partner. Select its field statically for fixed taps.
                # The interleaved load operates on 32-bit elements. Widening
                # smaller inputs must retain byte-addressed predicated reads.
                if (dense and source.dtype.value == 'f32' and step == 2 and extent % 2 == 0
                        and window.attr('stride') == step and constants and tap in constants):
                    field = (constants[tap] * window.attr('dilation') - window.attr('padding')[0]) % 2
                coords[selected] = zero
                positions = driver.emit(body, 'arm_index_i32', 'vi32', driver.cast(body, start, 'i32'),
                                        driver.const(body, step, 'i32'))
                for op, limit in (('ge', 0), ('lt', extent)):
                    value = driver.emit(body, 'arm_splat_i32', 'vi32', driver.const(body, limit, 'i32'))
                    valid = driver.emit(body, 'arm_integer_'+op, 'vpred', active, positions, value)
                    active = driver.emit(body, 'arm_logical_and', 'vpred', active, active, valid)
            else:
                inside = driver.binary(body, 'and', driver.binary(body, 'ge', start, zero, 'bool'),
                                       driver.binary(body, 'lt', start, driver.const(body, extent), 'bool'), 'bool')
                coords[selected] = driver.emit(body, 'select', 'i64', inside, start, zero)
                count = driver.emit(body, 'select', 'i64', inside, driver.const(body, driver.lanes), zero)
                valid = driver.emit(body, 'arm_predicate', 'vpred', count)
                active = driver.emit(body, 'arm_logical_and', 'vpred', active, active, valid)

    floating = source.dtype.floating
    vector, scalar = ('vf32', 'f32') if floating else ('vi32', 'i32')
    pad = driver.emit(body, 'arm_splat' if floating else 'arm_splat_i32', vector,
                      driver.const(body, 0, scalar))
    base = driver.view_offset(source, tuple(coords), body)
    if fields:
        address = driver.binary(body, 'mul', base, driver.const(body, 4))
        return driver.emit(body, 'arm_source_words', 'vi32', active, address, input=driver.inputs[source])
    stride = (driver.const(body, 1) if dense else
              zero if axis is None else driver.view_stride(source, axis, body))
    attrs = dict(input=driver.inputs[source], storage=source.dtype.value, zero_fallback=True)
    indirect = []
    gathered = driver.emit(indirect, 'arm_gather', vector, active, positions, pad, stride, base,
                           input_offset=True, index_extent=bound, **attrs)
    if field is not None:
        # A left-padded block may start before the allocation. Keep its
        # original predicated indexed read, even when only one lane is invalid.
        start = driver.binary(body, 'sub', first, driver.const(body, field))
        guard = driver.binary(body, 'and', driver.binary(body, 'ge', start, zero, 'bool'),
                              driver.binary(body, 'lt', start, driver.const(body, bound), 'bool'), 'bool')
        direct = []
        address = driver.binary(direct, 'add', base, start)
        loaded = driver.emit(direct, 'arm_load_field', vector, active, address,
                             input=driver.inputs[source], field=field)
        value = driver.value(vector)
        body.append(Instruction('if_values', args=(guard, loaded, gathered),
                                attrs={'results': (value,), 'then_count': len(direct)}, body=direct+indirect))
    elif increment == 1:
        contiguous = driver.binary(body, 'eq', stride, driver.const(body, 1), 'bool')
        in_row = driver.binary(body, 'and', driver.binary(body, 'ge', first, zero, 'bool'),
                               driver.binary(body, 'lt', first, driver.const(body, bound), 'bool'), 'bool')
        direct = []
        lanes = driver.emit(direct, 'arm_index_i32', 'vi32', driver.const(direct, 0, 'i32'),
                            driver.const(direct, 1, 'i32'))
        loaded = driver.emit(direct, 'arm_gather', vector, active, lanes, pad, driver.const(direct, 1),
                             driver.binary(direct, 'add', base, first), affine_view=True, unit_stride=True,
                             **attrs)
        value = driver.value(vector)
        guard = driver.binary(body, 'and', contiguous, in_row, 'bool')
        body.append(Instruction('if_values', args=(guard, loaded, gathered),
                                attrs={'results': (value,), 'then_count': len(direct)}, body=direct+indirect))
    else:
        body.extend(indirect)
        value = gathered
    if not floating:
        value = driver.emit(body, 'arm_cast', 'vf32', predicate, value, source=source.dtype.value, target='f32')
    return value


def _transpose_runs(kernel, target, *, packed=False):
    """Prove that rows of the destination enumerate complete interleaved fields."""
    import math
    from .vector_domain import axis
    from .sve_reduction import SVEReductionLowerer
    from .schedule import Schedule
    if (len(kernel.outputs) != 1 or not target.sme_bits or not target.sve_bits
            or not {'sme', 'sve', 'sve2'} <= set(target.features)):
        return None
    out = kernel.outputs[0]
    if (out.op != 'reshape' or len(out.shape) != 2 or out.dtype.value != 'f32'
            or not any(n.op == 'window' for n in kernel.nodes)
            or any(n.op not in ('input', 'window', 'transpose', 'reshape')
                   or any(type(s) is not int or s <= 0 for s in n.shape)
                   for n in kernel.semantic_nodes)):
        return None
    source = out.args[0]
    field, spatial = 0, axis(source.shape)
    lanes = target.sme_bits // 32
    # A separate transpose is worthwhile only for wide runs. Direct
    # panel preparation also avoids an intermediate for narrower runs.
    if (spatial < 2 or source.shape[field] % lanes
            or source.shape[spatial] <= (1 if packed else lanes)):
        return None
    vector = Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1))
    d = SVEReductionLowerer(kernel, vector, target)
    access = _window_access(d, source, spatial)
    if access is None:
        return None
    leaf, _, steps = access
    coords = list(range(len(source.shape)))
    tap = None
    for kind, data in steps:
        if kind == 'transpose':
            coords = [coords[data.index(i)] for i in range(len(data))]
        elif kind == 'reshape':
            mapping, rank = data
            coords = [coords[mapping[i]] if i in mapping else None for i in range(rank)]
        else:
            window, selected, varying, step, extent = data
            offset = coords.pop()
            if field in (offset, coords[selected]):
                return None
            if varying:
                if coords[selected] != spatial or step != 1:
                    return None
                tap, distance = offset, window.attr('dilation')
    if (tap is None or not field < tap < spatial or not coords or coords[-1] != field
            or leaf.shape[-1] != source.shape[field] or leaf.dtype.value != 'f32'
            or math.prod(source.shape[:tap+1]) != out.shape[0]
            or not 2 <= source.shape[tap] <= 8 or (source.shape[tap]-1)*distance >= lanes
            or source.shape[spatial] + 2 * lanes >= 2**31):
        return None
    return d, access, tap, distance, spatial


def transpose_schedule(kernel, target):
    from .schedule import Schedule
    if _transpose_runs(kernel, target) is not None:
        lanes = target.sme_bits // 32
        return Schedule(matrix_engine='sme', tile=(lanes, lanes, 1))


def lower_transpose_runs(kernel, schedule, target):
    """Transpose interleaved fields in ZA before producing shifted output runs."""
    from dataclasses import replace
    d, access, tap, distance, spatial = _transpose_runs(kernel, target)
    out = kernel.outputs[0]
    fallback = materialize_reshape(d)
    d.schedule = schedule
    d.lanes = target.sme_bits // 32
    guard = _write_runs(d, out, access, tap, distance, spatial, fallback.body)
    return replace(d.make_program(guard, workspace_bytes=0), sve_bits=target.sve_bits)


def pack_shifted_rows(l, node, axis, base, order, panel):
    """Write window runs directly in the consuming product's K-major panels."""
    from .ir import Kernel
    from .sme_operand_fusion import OperandExpression
    if axis != 1 or not panel or l.lanes != l.packing_lanes or l.schedule._fp32_panel_depth:
        raise NotImplementedError('shifted rows require a full-depth RHS panel and matching vector lengths')
    layout = _transpose_runs(Kernel('pack', node), l.packing_target, packed=True)
    if layout is None:
        raise NotImplementedError('window coordinates do not form complete interleaved fields')
    _, access, tap, distance, spatial = layout
    d = OperandExpression(l)
    packed = base, order, panel
    fallback = _shared_runs(d, access, node.args[0], spatial, node, packed)
    if fallback is None:
        raise NotImplementedError('unsupported shifted rows')
    return _write_runs(d, node, access, tap, distance, spatial, fallback, packed)


def _panel_store(d, body, out, row, column, width, active, value, packed):
    """Split a vector at most once, without reordering its active lanes."""
    panel = packed[-1]
    dst = d.packed_offset(out, (row, column), body, *packed)
    if width % d.lanes == 0 or panel % width == 0:
        body.append(Instruction('arm_workspace_store', args=(active, dst, value)))
        return
    span = d.const(body, panel)
    remaining = d.binary(body, 'sub', span, d.emit(body, 'rem', 'i64', column, span))
    left = d.emit(body, 'arm_predicate', 'vpred', remaining)
    first = d.emit(body, 'arm_logical_and', 'vpred', active, active, left)
    second = d.emit(body, 'arm_logical_not', 'vpred', active, left)
    body.append(Instruction('arm_workspace_store', args=(first, dst, value)))
    # Crossing into the next panel skips its other rows. On the last
    # panel even an inactive store must form an in-bounds base pointer.
    last = (out.shape[1] - 1) // panel * panel
    exists = d.binary(body, 'lt', column, d.const(body, last), 'bool')
    delta = d.emit(body, 'select', 'i64', exists, d.const(body, (out.shape[0]-1)*panel), d.const(body, 0))
    nxt = d.binary(body, 'add', dst, delta)
    body.append(Instruction('arm_workspace_store', args=(second, nxt, value)))


def _write_runs(d, out, access, tap, distance, spatial, fallback, packed=None):
    import math
    shape = out.args[0].shape
    lanes = d.lanes
    leaf = access[0]
    guard = []
    direct = d.binary(guard, 'eq', d.view_stride(leaf, len(leaf.shape)-1, guard), d.const(guard, 1), 'bool')
    other = d.emit(guard, 'logical_not', 'bool', direct)
    width, taps = shape[spatial], shape[tap]
    pitch = math.prod(shape[1:tap+1])
    halo = (taps-1)*distance
    band, block, group, chunk, fx = (d.value('i64') for _ in range(5))
    outer, fields, rows, tile, stores = [], [], [], [], []
    origin = d.binary(outer, 'mul', band, d.const(outer, width))
    batch = d.unravel(shape[tap+1:spatial], band, outer)
    start = d.binary(fields, 'mul', block, d.const(fields, lanes))
    zero = d.const(outer, 0)
    full = d.emit(outer, 'arm_full_predicate', 'vpred')
    prefix = (start,) + d.unravel(shape[1:tap], group, rows) + (zero,) + batch
    suffix = (zero,) * (len(shape)-spatial-1)
    col = d.binary(tile, 'mul', chunk, d.const(tile, lanes))
    dest = d.binary(tile, 'add', origin, col)
    active = d.emit(tile, 'arm_predicate', 'vpred', d.binary(tile, 'sub', d.const(tile, width), col))
    # One row of ZA holds all fields at a single position. A vertical
    # read recovers adjacent positions for just one field.
    for bank, extent in enumerate((lanes, halo)):
        loads = []
        p = d.value('i64')
        pos = d.binary(loads, 'add', col, p)
        if bank:
            pos = d.binary(loads, 'add', pos, d.const(loads, lanes))
        bits = _read(d, access, prefix + (pos,) + suffix, full, loads, fields=True)
        loads.append(Instruction('arm_za_write_i32', args=(full, p, bits), attrs={'tile': bank}))
        tile.append(Instruction('for', attrs={'iv': p, 'extent': extent, 'unroll_count': min(4, extent)}, body=loads))
    first = d.emit(stores, 'arm_za_read_vertical_f32', 'vf32', full, fx, tile=0)
    tail = d.emit(stores, 'arm_predicate', 'vpred', d.const(stores, halo))
    second = d.emit(stores, 'arm_za_read_vertical_f32', 'vf32', tail, fx, tile=1)
    row = d.binary(stores, 'mul', d.binary(stores, 'add', start, fx), d.const(stores, pitch))
    row = d.binary(stores, 'add', row, d.binary(stores, 'mul', group, d.const(stores, taps)))
    for i in range(taps):
        v = first if not i else d.emit(stores, 'arm_ext_f32', 'vf32', first, second, shift=i*distance)
        index = d.binary(stores, 'add', row, d.const(stores, i))
        if packed is not None:
            _panel_store(d, stores, out, index, dest, width, active, v, packed)
            continue
        address = d.linear_offset(out.shape, (index, dest), stores)
        stores.append(Instruction('arm_store', args=(active, address, v), attrs={'output': 0}))
    def loop(iv, n, body):
        return Instruction('for', attrs={'iv': iv, 'extent': n}, body=body)
    tile.append(loop(fx, lanes, stores))
    rows.append(loop(chunk, (width+lanes-1)//lanes, tile))
    fields.append(loop(group, pitch//taps, rows))
    outer.append(loop(block, shape[0]//lanes, fields))
    stream = Instruction('arm_stream', body=[loop(band, out.shape[1]//width, outer)])
    guard.extend([Instruction('if', args=(direct,), body=[stream]),
                  Instruction('if', args=(other,), body=fallback)])
    return guard
