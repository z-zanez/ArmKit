"""Predicated unit-stride windows over pure FP32 expressions."""


def lower_spatial_columns(driver):
    """Materialize K by spatial windows as contiguous pixel runs per tap."""
    from .lowering import Instruction
    if len(driver.kernel.outputs) != 1:
        return None
    out = driver.kernel.outputs[0]
    if out.op != 'reshape' or len(out.shape) != 2 or out.dtype.value != 'f32':
        return None
    view = out.args[0]
    if view.op != 'transpose' or view.attr('axes') != (2, 5, 6, 0, 3, 4, 1):
        return None
    wx = view.args[0]
    if wx.op != 'window' or wx.attr('axis') != 4 or wx.attr('stride') != 1:
        return None
    wy = wx.args[0]
    if wy.op != 'window' or wy.attr('axis') != 3:
        return None
    grouped = wy.args[0]
    if grouped.op != 'reshape' or grouped.args[0].op != 'input' or len(grouped.args[0].shape) != 4:
        return None
    image = grouped.args[0]
    batches, channels, height, width = image.shape
    _, _, _, oh, ow, kh, kw = wx.shape
    if (grouped.shape != (batches, 1, channels, height, width)
            or out.shape != (channels * kh * kw, batches * oh * ow)
            or not all((*image.shape, oh, ow)) or kw > driver.lanes):
        return None
    body = []
    zero = driver.emit(body, 'arm_splat', 'vf32', driver.const(body, 0., 'f32'))
    indices = driver.emit(body, 'arm_index_i32', 'vi32', driver.const(body, 0, 'i32'),
                          driver.const(body, 1, 'i32'))
    stride = driver.view_stride(image, 3, body)
    def loop(code, extent):
        iv, inner = driver.value('i64'), []
        code.append(Instruction('for', attrs={'iv': iv, 'extent': extent}, body=inner))
        return iv, inner

    channel, cbody = loop(body, channels)
    batch, bbody = loop(cbody, batches)
    y, ybody = loop(bbody, oh)
    ky, taps = loop(ybody, kh)
    def constant(value):
        return driver.const(taps, value)
    source_y = driver.binary(taps, 'add', driver.binary(taps, 'mul', y, constant(wy.attr('stride'))),
                             driver.binary(taps, 'mul', ky, constant(wy.attr('dilation'))))
    source_y = driver.binary(taps, 'sub', source_y, constant(wy.attr('padding')[0]))
    valid = driver.emit(taps, 'and', 'bool', driver.emit(taps, 'ge', 'bool', source_y, constant(0)),
                        driver.emit(taps, 'lt', 'bool', source_y, constant(height)))
    safe_y = driver.emit(taps, 'select', 'i64', valid, source_y, constant(0))
    ymask = driver.emit(taps, 'arm_predicate', 'vpred',
                        driver.emit(taps, 'select', 'i64', valid, constant(driver.lanes), constant(0)))
    base_k = driver.linear_offset((channels,kh,kw), (channel,ky,constant(0)), taps)
    base_m = driver.linear_offset((batches,oh,ow), (batch,y,constant(0)), taps)
    for kx in range(kw):
        shift = kx * wx.attr('dilation') - wx.attr('padding')[0]
        left = min(ow, max(0, -shift))
        right = min(ow, max(left, width - shift))
        k = driver.binary(taps, 'add', base_k, constant(kx))
        for begin, end, read in ((0,left,False), (left,right,True), (right,ow,False)):
            if begin == end:
                continue
            vector, inner = loop(taps, (end - begin + driver.lanes - 1) // driver.lanes)
            x = driver.binary(inner, 'mul', vector, driver.const(inner, driver.lanes))
            active = driver.emit(inner, 'arm_predicate', 'vpred',
                                 driver.binary(inner, 'sub', driver.const(inner,end-begin),x))
            x = driver.binary(inner, 'add', x, driver.const(inner, begin))
            value = zero
            if read:
                sx = driver.binary(inner, 'add', x, driver.const(inner, shift))
                address = driver.view_offset(image, (batch,channel,safe_y,sx), inner)
                pg = driver.emit(inner,'arm_logical_and','vpred',active,active,ymask)
                value = driver.emit(inner,'arm_gather','vf32',pg,indices,zero,stride,address,
                                    input=driver.inputs[image],storage='f32',index_extent=driver.lanes,affine_view=True)
            m = driver.binary(inner,'add',base_m,x)
            offset = driver.output_offset(out.shape,(k,m),inner)
            inner.append(Instruction('arm_store', args=(active,offset,value), attrs={'output':0}))
    return driver.make_program(body, workspace_bytes=0)


def pure_sources(driver, source):
    """Bound the pure expression traversed by a vector window or its adjoint."""
    pending, seen = [source], set()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        if len(seen) > 128 or value in driver.filling_materialized:
            return None
        if value in driver.materialized or value in driver.region_values:
            continue
        if value.op not in {'input', 'constant', 'constant_table', 'add', 'sub', 'mul',
                            'reshape', 'transpose', 'index', 'broadcast_to'}:
            return None
        pending.extend(value.args)
    return seen


def lower(driver, node, indices, axis, predicate, body):
    source = node.args[0]
    selected = node.attr('axis')
    if node.dtype.value != 'f32' or axis < 0:
        return None
    if source.op == 'window' or node.attr('stride') != 1 or source.op == 'cast':
        from .window_input import lower as input_window
        value = input_window(driver, node, indices, axis, predicate, body)
        if value is not None:
            return value
    if axis == selected and node.attr('stride') == 1:
        source_axis = selected
    elif axis == len(node.shape) - 1 and node.attr('dilation') == 1:
        source_axis = selected
    elif axis < len(source.shape) and axis != selected:
        source_axis = axis
    else:
        return None
    extent = source.shape[selected]
    largest = ((node.shape[selected] - 1) * node.attr('stride')
               + (node.shape[-1] - 1) * node.attr('dilation'))
    padding = node.attr('padding')[0]
    if not 0 <= extent < 2**31 or not 0 <= padding < 2**31 or largest + driver.lanes >= 2**31:
        return None
    if pure_sources(driver, source) is None:
        return None
    zero = driver.emit(body, 'arm_splat', 'vf32', driver.const(body, 0., 'f32'))
    if extent == 0:
        return zero
    origin = driver.binary(body, 'mul', indices[selected], driver.const(body, node.attr('stride')))
    within = driver.binary(body, 'mul', indices[-1], driver.const(body, node.attr('dilation')))
    origin = driver.binary(body, 'sub', driver.binary(body, 'add', origin, within),
                           driver.const(body, padding))
    coordinates = list(indices[:-1])
    coordinates[selected] = origin
    if source_axis != selected:
        # A complete SIMD group shares one window position. Its vector
        # coordinate and original tail predicate belong to the source axis.
        if node.attr('padding') == (0, 0):
            return driver.vector_expression(source, tuple(coordinates), source_axis, predicate, body, {})
        start = driver.const(body, 0)
        low = driver.emit(body, 'ge', 'bool', origin, start)
        high = driver.emit(body, 'lt', 'bool', origin, driver.const(body, extent))
        inside = driver.emit(body, 'and', 'bool', low, high)
        coordinates[selected] = driver.emit(body, 'select', 'i64', inside, origin, start)
        count = driver.emit(body, 'select', 'i64', inside, driver.const(body, driver.lanes), start)
        mask = driver.emit(body, 'arm_predicate', 'vpred', count)
        valid = driver.emit(body, 'arm_logical_and', 'vpred', predicate, predicate, mask)
        value = driver.vector_expression(source, tuple(coordinates), source_axis, valid, body, {})
        return driver.emit(body, 'arm_select', 'vf32', predicate, valid, value, zero)
    positions = driver.emit(body, 'arm_index_i32', 'vi32', driver.cast(body, origin, 'i32'),
                            driver.const(body, 1, 'i32'))
    lower_bound = driver.emit(body, 'arm_splat_i32', 'vi32', driver.const(body, 0, 'i32'))
    upper_bound = driver.emit(body, 'arm_splat_i32', 'vi32', driver.const(body, extent, 'i32'))
    low = driver.emit(body, 'arm_integer_ge', 'vpred', predicate, positions, lower_bound)
    high = driver.emit(body, 'arm_integer_lt', 'vpred', predicate, positions, upper_bound)
    valid = driver.emit(body, 'arm_logical_and', 'vpred', predicate, low, high)
    value = driver.vector_expression(source, tuple(coordinates), source_axis, valid, body, {})
    return driver.emit(body, 'arm_select', 'vf32', predicate, valid, value, zero)
