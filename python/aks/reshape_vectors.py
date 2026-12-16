"""Vector reads through reshapes, accounting for the source's physical strides."""

import math

from .lowering import Instruction


def materialize_permutation(d):
    """Traverse a permuted, collapsed tensor along its original fast axis."""
    if (len(d.kernel.outputs) != 1 or d.materialized or d.region_plan or d.buffer_refs
            or d.schedule.matrix_engine != 'sve'
            or d.schedule.vector_loop != 'masked' or d.preparations):
        return None
    out, = d.kernel.outputs
    if out.op != 'reshape' or out.dtype.value not in {'f32', 'i32'}:
        return None
    view = out.args[0]
    if (view.op != 'transpose' or view.args[0].op != 'input'
            or len(view.shape) <= len(out.shape) or not math.prod(view.shape)
            or view.shape[-1] >= d.lanes or len(d.kernel.inputs) != 1):
        return None
    src = view.args[0]
    axis = view.attr('axes').index(len(src.shape)-1)
    width = view.shape[axis]
    step = math.prod(view.shape[axis+1:])
    if width < d.lanes or step <= 1 or (d.lanes-1)*step >= 2**31:
        return None
    # Strided destinations can reuse the standard store lowering only
    # when the entire vector advances one coordinate on a single axis.
    dest_axis = next((i for i, n in enumerate(out.shape)
                      if n == width and math.prod(out.shape[i+1:]) == step), None)
    strided = d.schedule.output_layout == 'strided'
    if strided and dest_axis is None:
        return None
    rows, inner = [], []
    row, chunk = d.value('i64'), d.value('i64')
    shape = view.shape[:axis] + view.shape[axis+1:]
    idx = d.unravel(shape, row, rows)
    col = d.binary(inner, 'mul', chunk, d.const(inner, d.lanes))
    coords = idx[:axis] + (col,) + idx[axis:]
    pg = d.emit(inner, 'arm_predicate', 'vpred', d.binary(inner, 'sub', d.const(inner, width), col))
    base = d.view_offset(view, coords, inner)
    stride = d.view_stride(src, len(src.shape)-1, rows)
    zero, one = d.const(rows, 0, 'i32'), d.const(rows, 1, 'i32')
    lanes = d.emit(rows, 'arm_index_i32', 'vi32', zero, one)
    dtype = 'vf32' if src.dtype.floating else 'vi32'
    pad = d.emit(rows, 'arm_splat' if src.dtype.floating else 'arm_splat_i32', dtype,
                 d.const(rows, 0, src.dtype.value))
    value = d.emit(inner, 'arm_gather', dtype, pg, lanes, pad, stride, base,
                   input=d.inputs[src], storage=src.dtype.value, index_extent=d.lanes, affine_view=True)
    dest = d.linear_offset(view.shape, coords, inner)
    if strided:
        store = 'arm_store' if src.dtype.floating else 'arm_store_i32'
        inner.append(Instruction(store, args=(pg, dest, value),
                                 attrs={'output': 0, 'vector_axis': dest_axis}))
    else:
        offsets = d.emit(rows, 'arm_index_i32', 'vi32', zero, d.const(rows, step, 'i32'))
        inner.append(Instruction('arm_output_scatter_store', args=(pg, dest, offsets, value),
                                 attrs={'output': 0, 'storage': src.dtype.value}))
    rows.append(Instruction('for', attrs={'iv': chunk, 'extent': (width+d.lanes-1)//d.lanes}, body=inner))
    return d.make_program([Instruction('for', attrs={'iv': row, 'extent': math.prod(shape)}, body=rows)],
                          workspace_bytes=0)


def lower(driver, node, indices, axis, predicate, body, cache):
    source = node.args[0]
    if (axis >= 0 and axis < len(node.shape) - 1 and source.op == 'input'
            and node.shape[:axis+1] == source.shape[:axis+1]
            and source not in driver.materialized and source not in driver.region_values
            and min(source.shape, default=0) > 0):
        linear = driver.linear_offset(node.shape[axis+1:], indices[axis+1:], body)
        suffix = driver.unravel(source.shape[axis+1:], linear, body)
        return driver.vector_expression(source, indices[:axis+1] + suffix, axis, predicate, body, cache)
    if not node.shape or not source.shape or axis != len(node.shape) - 1:
        return None
    # The final coordinate is SSA-identical to one produced by splitting
    # a wider row. Both layouts must preserve the same segment boundaries.
    span = cache.get(('row-span', indices[-1].name, predicate.name))
    if (span and node.shape[-1] % span == 0 and source.shape[-1] % span == 0
            and source.shape[-1] > 1 and node.dtype.value in {'i32', 'bool', 'f32'}):
        coordinates = cache.get(('row-grid', indices[-1].name, predicate.name, source.shape))
        if coordinates is None:
            linear = driver.linear_offset(node.shape, indices, body)
            coordinates = driver.unravel(source.shape, linear, body)
        cache[('row-span', coordinates[-1].name, predicate.name)] = span
        return driver.vector_expression(source, coordinates, len(source.shape) - 1,
                                        predicate, body, cache)
    repeated = _repeated_row(driver, node, indices, predicate, body, cache)
    if repeated is not None:
        return repeated
    suffix = source.shape[axis:]
    if (source in driver.inputs and source.op == 'input' and source not in driver.region_values
            and source not in driver.materialized and node.dtype.value in
            {'i8', 'u8', 'i32', 'bf16', 'f16', 'f32'}
            and source.shape[:axis] == node.shape[:axis] and len(suffix) > 1
            and min(suffix) > 0 and math.prod(suffix) == node.shape[-1]):
        return _flattened_input(driver, node, indices, axis, predicate, body, cache)
    return _within_row(driver, node, indices, axis, predicate, body, cache)


def paired_fields(driver, node, indices, axis, predicate, body, cache):
    """Extract alternating fields before interleaving a repeated input."""
    if axis < 0 or axis != len(node.shape) - 1 or node.dtype.value != 'i32':
        return None
    chunk = cache.get(('full_chunk', indices[-1], predicate))
    if not chunk or chunk[1] % (2 * driver.lanes) or chunk[2] % driver.lanes:
        return None
    shifted, mask = node.args
    if shifted.op != 'shift_right' or shifted.dtype.value != 'i32' or mask.op != 'constant' or mask.shape:
        return None
    packed, offset = shifted.args
    if (packed.op != 'reshape' or packed.dtype.value != 'i32' or packed.shape != node.shape
            or offset.op != 'mul' or offset.dtype.value != 'i32' or offset.shape != node.shape[-1:]):
        return None
    parity, distance = offset.args
    if (parity.op != 'modulo' or distance.op != 'constant' or distance.shape
            or not 0 < distance.attr('value') < 32):
        return None
    seq, period = parity.args
    if (seq.op != 'arange' or seq.attr('start') != 0 or seq.attr('step') != 1
            or period.op != 'constant' or period.shape or period.attr('value') != 2
            or any(x in driver.materialized or x in driver.region_values
                   for x in (shifted, packed, offset, parity, seq, period, distance, mask))):
        return None
    return _repeated_row(driver, packed, indices, predicate, body, cache,
                         fields=(distance.attr('value'), mask.attr('value')))


def _repeated_row(driver, node, indices, predicate, body, cache, fields=None):
    """Load the distinct source lanes once when a broadcast axis is folded into a row."""
    broadcast = node.args[0]
    if (broadcast.op != 'broadcast_to' or broadcast in driver.materialized
            or broadcast in driver.region_values or node.dtype.value not in {'f32', 'i32'}
            or driver.schedule.matrix_engine != 'sve'):
        return None
    view = broadcast.args[0]
    conversion = None
    if (view.op == 'cast' and view not in driver.materialized and view not in driver.region_values
            and (view.args[0].dtype.value, view.dtype.value) in {
                ('u8', 'i32'), ('i8', 'i32'), ('f16', 'f32'), ('bf16', 'f32')}):
        # Normalization can place widening either side of the singleton axis.
        conversion, view = view, view.args[0]
    if view.op != 'reshape' or view in driver.materialized or view in driver.region_values:
        return None
    source = view.args[0]
    read_identity = source
    if conversion is not None:
        read_identity = conversion
        source = source.cast(conversion.dtype)
    repeat = broadcast.shape[-1]
    if fields is not None and (repeat != 2 or driver.lanes <= repeat):
        return None
    if (not source.shape or type(repeat) is not int or repeat <= 1
            or (repeat < driver.lanes and (repeat & (repeat - 1) or driver.lanes % repeat))
            or view.shape != (*source.shape, 1)
            or broadcast.shape != (*source.shape, repeat)
            or node.shape != (*source.shape[:-1], source.shape[-1] * repeat)):
        return None
    leaf = source
    while leaf.op == 'cast' and leaf not in driver.materialized:
        leaf = leaf.args[0]
    if leaf not in driver.materialized and leaf.op != 'input':
        if leaf.op != 'take' or leaf.args[0].op != 'input':
            return None
        from .static_indices import in_bounds
        index = leaf.args[1]
        if index not in driver.materialized and not in_bounds(index, leaf.args[0].shape[leaf.attr('axis')]):
            return None
    chunk = cache.get(('full_chunk', indices[-1], predicate))
    row = tuple(None if n == 1 else index for n, index in zip(source.shape[:-1], indices[:-1]))
    if chunk is not None and repeat >= driver.lanes:
        iv, width, offset = chunk
        period = math.gcd(width, repeat)
        if offset % period + driver.lanes <= period:
            if width == repeat:
                group = iv
                key = ('chunk-broadcast', read_identity, row, iv, repeat, predicate)
                if key in cache:
                    return cache[key]
            else:
                group = driver.binary(body, 'idiv', indices[-1], driver.const(body, repeat))
            coords = indices[:-1] + (group,)
            if (getattr(driver, '_factor_stream_origin', False)
                    and source.op == 'cast' and source.args[0].dtype.value == 'f16'
                    and source.dtype.value == 'f32' and source not in driver.materialized
                    and source not in driver.region_values):
                # Widen after the broadcast to keep the load and conversion in SVE.
                half = driver.expression(source.args[0], coords, body, {})
                result = driver.emit(body, 'arm_broadcast_half', 'vf32', predicate, half)
            else:
                term = driver.expression(source, coords, body, {})
                scalar, vector = ('f32', 'vf32') if source.dtype.floating else ('i32', 'vi32')
                result = driver.emit(body, 'arm_splat' if source.dtype.floating else 'arm_splat_i32',
                                     vector, driver.cast(body, term, scalar))
            if width == repeat:
                cache[key] = result
            return result
    if repeat >= driver.lanes:
        return _broadcast_runs(driver, source, repeat, indices, predicate, body)
    axis = len(node.shape) - 1
    divisor = driver.const(body, repeat)
    if chunk is not None and chunk[1] % repeat == 0 and chunk[2] % repeat == 0:
        # Two complete adjacent output vectors consume one source vector.
        # Only widen a load when the entire pair belongs to this proven chunk.
        iv, width, offset = chunk
        if repeat == 2 and width % (2 * driver.lanes) == 0 and offset % driver.lanes == 0:
            pair, half = divmod(offset // driver.lanes, 2)
            key = ('expanded-pair', read_identity, row, iv, width, pair, predicate)
            if not half:
                first = driver.binary(body, 'idiv', indices[-1], divisor)
                value = driver.vector_expression(source, indices[:-1] + (first,), axis,
                                                 predicate, body, {})
                cache[key] = (driver.emit(body, 'arm_reinterpret_i32', 'vi32', value)
                              if source.dtype.floating else value)
            if key in cache:
                if fields is not None:
                    distance, mask = fields
                    decoded = (*key, fields)
                    if decoded not in cache:
                        bits = cache[key]
                        literal = driver.emit(body, 'arm_splat_i32', 'vi32',
                                              driver.const(body, mask, 'i32'))
                        lo = driver.emit(body, 'arm_integer_bit_and', 'vi32', predicate, bits, literal)
                        hi = driver.emit(body, 'arm_shift_right_i32', 'vi32', predicate, bits, bits=distance)
                        hi = driver.emit(body, 'arm_integer_bit_and', 'vi32', predicate, hi, literal)
                        cache[decoded] = (lo, hi)
                    return driver.emit(body, 'arm_zip_i32', 'vi32', *cache[decoded], half=half)
                bits = driver.emit(body, 'arm_zip_i32', 'vi32', cache[key], cache[key], half=half)
                return (driver.emit(body, 'arm_reinterpret_f32', 'vf32', bits)
                        if source.dtype.floating else bits)
        if fields is not None:
            return None
        return _expand_lanes(driver, source, indices, axis, predicate, body, divisor, repeat)
    full = driver.emit(body, 'arm_predicate', 'vpred', driver.const(body, driver.lanes))
    inactive = driver.emit(body, 'arm_logical_not', 'vpred', full, predicate)
    complete = driver.emit(body, 'logical_not', 'bool', driver.emit(body, 'arm_any', 'bool', inactive))
    remainder = driver.binary(body, 'rem', indices[-1], divisor)
    aligned = driver.binary(body, 'eq', remainder, driver.const(body, 0), 'bool')
    use_vector = driver.binary(body, 'and', complete, aligned, 'bool')
    direct, fallback = [], []
    loaded = _expand_lanes(driver, source, indices, axis, full, direct, divisor, repeat)
    other = driver.scalar_lanes(node, indices, axis, predicate, fallback)
    result = driver.value(loaded.dtype)
    body.append(Instruction('if_values', args=(use_vector, loaded, other),
                            attrs={'results': (result,), 'then_count': len(direct)}, body=direct + fallback))
    return result


def _expand_lanes(driver, source, indices, axis, full, direct, divisor, repeat):
    first = driver.binary(direct, 'idiv', indices[-1], divisor)
    needed = driver.emit(direct, 'arm_predicate', 'vpred', driver.const(direct, driver.lanes // repeat))
    value = driver.vector_expression(source, indices[:-1] + (first,), axis, needed, direct, {})
    floating = source.dtype.floating
    bits = driver.emit(direct, 'arm_reinterpret_i32', 'vi32', value) if floating else value
    positions = driver.emit(direct, 'arm_index_i32', 'vi32', driver.const(direct, 0, 'i32'),
                            driver.const(direct, 1, 'i32'))
    mapping = driver.emit(direct, 'arm_shift_right_i32', 'vi32', full, positions,
                          bits=repeat.bit_length() - 1)
    bits = driver.emit(direct, 'arm_table_i32', 'vi32', bits, mapping)
    return driver.emit(direct, 'arm_reinterpret_f32', 'vf32', bits) if floating else bits


def _broadcast_runs(driver, source, repeat, indices, predicate, body):
    """A vector no wider than a run can consume at most two distinct values."""
    divisor = driver.const(body, repeat)
    start = indices[-1]
    first = driver.binary(body, 'idiv', start, divisor)
    remaining = driver.binary(body, 'sub', divisor, driver.binary(body, 'rem', start, divisor))
    prefix = driver.emit(body, 'arm_predicate', 'vpred', remaining)
    left = driver.emit(body, 'arm_logical_and', 'vpred', predicate, predicate, prefix)
    right = driver.emit(body, 'arm_logical_not', 'vpred', predicate, prefix)
    scalar, vector = ('f32', 'vf32') if source.dtype.floating else ('i32', 'vi32')
    zero = driver.const(body, 0, scalar)

    def read(group, mask):
        # A tail or sparse mask may skip either run. Only read a live source.
        active = driver.emit(body, 'arm_any', 'bool', mask)
        block = []
        term = driver.expression(source, indices[:-1] + (group,), block, {})
        value = driver.value(scalar)
        block_value = driver.cast(block, term, scalar)
        body.append(Instruction('if_value', value, (active, block_value, zero), body=block))
        splat = 'arm_splat' if source.dtype.floating else 'arm_splat_i32'
        return driver.emit(body, splat, vector, value)

    a = read(first, left)
    b = read(driver.binary(body, 'add', first, driver.const(body, 1)), right)
    select = 'arm_select' if source.dtype.floating else 'arm_integer_select'
    return driver.emit(body, select, vector, predicate, right, b, a)


def dense_suffix(driver, source, axis, body):
    """Test the physical strides of the axes merged into one logical row."""
    guard = None
    stride = 1
    for dim in range(len(source.shape) - 1, axis - 1, -1):
        if source.shape[dim] > 1:
            matches = driver.binary(body, 'eq', driver.view_stride(source, dim, body),
                                    driver.const(body, stride), 'bool')
            guard = matches if guard is None else driver.binary(body, 'and', guard, matches, 'bool')
        stride *= source.shape[dim]
    return guard


def _flattened_input(driver, node, indices, axis, predicate, body, cache):
    source = node.args[0]
    guard = dense_suffix(driver, source, axis, body)
    if guard is None:
        return None

    direct, fallback = [], []
    start = indices[:axis] + (driver.const(direct, 0),) * (len(source.shape) - axis)
    offset = driver.binary(direct, 'add', driver.view_offset(source, start, direct), indices[axis])
    floating = node.dtype.floating
    scalar, vector = ('f32', 'vf32') if floating else ('i32', 'vi32')
    zero = driver.emit(direct, 'arm_splat' if floating else 'arm_splat_i32', vector,
                       driver.const(direct, 0, scalar))
    lanes = driver.emit(direct, 'arm_index_i32', 'vi32', driver.const(direct, 0, 'i32'),
                        driver.const(direct, 1, 'i32'))
    loaded = driver.emit(direct, 'arm_gather', vector, predicate, lanes, zero,
                         driver.const(direct, 1), offset, input=driver.inputs[source],
                         storage=node.dtype.value, affine_view=True, unit_stride=True,
                         index_extent=driver.lanes)
    other = _within_row(driver, node, indices, axis, predicate, fallback, dict(cache))
    if other is None:
        other = driver.scalar_lanes(node, indices, axis, predicate, fallback)
    result = driver.value(vector)
    body.append(Instruction('if_values', args=(guard, loaded, other),
                            attrs={'results': (result,), 'then_count': len(direct)},
                            body=direct + fallback))
    return result


def _within_row(driver, node, indices, axis, predicate, body, cache):
    source = node.args[0]
    if (node.dtype.value not in {'f32', 'i32'} or source.shape[-1] < driver.lanes
            or node.shape[-1] <= source.shape[-1]
            or node.shape[-1] % source.shape[-1]):
        return None
    # A full, aligned chunk that maps to one source row needs neither
    # per-vector unravelling nor a branch to handle crossing a row boundary.
    chunk = cache.get(('full_chunk', indices[-1], predicate))
    if (chunk and chunk[1] == source.shape[-1] and chunk[2] + driver.lanes <= chunk[1]
            and source.shape[:-2] == node.shape[:-1]
            and source.shape[-2] * chunk[1] == node.shape[-1]):
        coordinates = indices[:-1] + (chunk[0], driver.const(body, chunk[2]))
        return driver.vector_expression(source, coordinates, len(source.shape) - 1,
                                        predicate, body, cache)
    linear = driver.linear_offset(node.shape, indices, body)
    coordinates = driver.unravel(source.shape, linear, body)
    contained = driver.binary(body, 'le', coordinates[-1],
                              driver.const(body, source.shape[-1] - driver.lanes), 'bool')
    yes, no = [], []
    value = driver.vector_expression(source, coordinates, len(source.shape) - 1,
                                     predicate, yes, dict(cache))
    fallback = driver.scalar_lanes(node, indices, axis, predicate, no)
    result = driver.value(value.dtype)
    # No producer is hoisted or eagerly materialized. Crossing vectors retain
    # the original per-lane mapping and predicate, including the final tail.
    body.append(Instruction('if_values', args=(contained, value, fallback),
        attrs={'results': (result,), 'then_count': len(yes), 'reshape_row_guard': True},
        body=yes + no))
    return result
