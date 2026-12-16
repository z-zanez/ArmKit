"""Preserve logical half-format bits at ordinary reference store boundaries."""
from .lowering import Instruction


def half_cast_frontier(lowerer, node):
    """A final FP32 conversion behind coordinate-preserving unit views."""
    from .sve_reduction import unit_reshape_axes
    views = []
    while node not in lowerer.materialized and node not in lowerer.region_values:
        if len(views) >= 32:
            return None
        if node.op == 'reshape':
            axes = unit_reshape_axes(node.args[0].shape, node.shape)
            if axes is None:
                return None
            views.append((node, axes))
            node = node.args[0]
        elif node.op == 'after' and lowerer.completed_capture_effect(node.args[0]):
            views.append((node, None))
            node = node.args[1]
        else:
            if node.op == 'cast' and node.dtype.value in {'f16', 'bf16'} and node.args[0].dtype.value == 'f32':
                return node, tuple(views)
            return None
    return None


def load_view(lowerer, node, indices, axis, predicate, body, *, raw_bits=False):
    from .access_analysis import AccessAnalysis
    view = AccessAnalysis().view(node)
    if view is None:
        return None
    offset = lowerer.view_offset(node, indices, body)
    stride = lowerer.view_stride(node, axis, body) if axis >= 0 else lowerer.const(body, 0)
    lanes = lowerer.emit(body, 'arm_index_i32', 'vi32', lowerer.const(body, 0, 'i32'),
                         lowerer.const(body, 1, 'i32'))
    dtype = 'vi32' if raw_bits else 'vf32'
    zero = lowerer.emit(body, 'arm_splat_i32' if raw_bits else 'arm_splat', dtype,
                         lowerer.const(body, 0, 'i32' if raw_bits else 'f32'))
    return lowerer.emit(body, 'arm_gather', dtype, predicate, lanes, zero, stride, offset,
        input=lowerer.inputs[view.leaf], storage=node.dtype.value, raw_bits=raw_bits,
        affine_view=True, index_extent=lowerer.lanes)


def read_value(lowerer, node, indices, axis, predicate, body):
    if axis >= 0 and node.shape[axis] == 1:
        axis = -1
    indices = tuple(lowerer.const(body, 0) if extent == 1 else index
                    for extent, index in zip(node.shape, indices))
    if node not in lowerer.materialized and node not in lowerer.region_values:
        if node.op == 'after':
            lowerer.expression(node.args[0], (), body, {})
            return read_value(lowerer, node.args[1], indices, axis, predicate, body)
        if node.op == 'broadcast_to':
            source = node.args[0]
            shift = len(node.shape) - len(source.shape)
            return read_value(lowerer, source, indices[shift:], axis - shift if axis >= shift else -1,
                              predicate, body)
        loaded = load_view(lowerer, node, indices, axis, predicate, body)
        if loaded is not None:
            return loaded
        if node.op == 'constant':
            return lowerer.vector_expression(node, indices, axis, predicate, body, {})
    return lowerer.scalar_lanes(node, indices, axis, predicate, body)


def store_bits(lowerer, node, indices, axis, predicate, body):
    if axis >= 0 and node.shape[axis] == 1:
        axis = -1
    indices = tuple(lowerer.const(body, 0) if extent == 1 else index
                    for extent, index in zip(node.shape, indices))
    frontier = half_cast_frontier(lowerer, node)
    if frontier is not None:
        conversion, views = frontier
        for view, axes in views:
            if view.op == 'after':
                lowerer.expression(view.args[0], (), body, {})
            else:
                indices = tuple(indices[axes[i]] if i in axes else lowerer.const(body, 0)
                                for i in range(len(view.args[0].shape)))
                axis = next((i for i, output in axes.items() if output == axis), -1)
        value = lowerer.vector_expression(conversion.args[0], indices, axis, predicate, body, {})
        if conversion.dtype.value == 'bf16':
            value = lowerer.emit(body, 'arm_bfloat_round', 'vf32', predicate, value,
                                 scalar_cast=True)
        return lowerer.emit(body, 'arm_half_bits', 'vi32', predicate, value, storage=conversion.dtype.value)
    if node in lowerer.region_values:
        return scalar_bits(lowerer, node, indices, axis, predicate, body)
    if node not in lowerer.materialized:
        if node.op == 'after':
            lowerer.expression(node.args[0], (), body, {})
            return store_bits(lowerer, node.args[1], indices, axis, predicate, body)
        if node.op == 'broadcast_to':
            source = node.args[0]
            shift = len(node.shape) - len(source.shape)
            return store_bits(lowerer, source, indices[shift:], axis - shift if axis >= shift else -1,
                              predicate, body)
        if node.op == 'select':
            condition, *values = node.args
            shift = len(node.shape) - len(condition.shape)
            selected = lowerer.vector_expression(condition, indices[shift:], axis - shift if axis >= shift else -1,
                                                  predicate, body, {})
            operands = []
            for value in values:
                shift = len(node.shape) - len(value.shape)
                operands.append(store_bits(lowerer, value, indices[shift:], axis - shift if axis >= shift else -1,
                                           predicate, body))
            return lowerer.emit(body, 'arm_integer_select', 'vi32', predicate, selected, *operands)
        loaded = load_view(lowerer, node, indices, axis, predicate, body, raw_bits=True)
        if loaded is not None:
            return loaded
        if node.op in {'transpose', 'index', 'reshape'}:
            return scalar_bits(lowerer, node, indices, axis, predicate, body)
    if node.dtype.value == 'bf16':
        from .sve_reference import vector_operand
        value = vector_operand(lowerer, node, indices, axis, predicate, body)
        value = lowerer.emit(body, 'arm_bfloat_round', 'vf32', predicate, value)
    else:
        value = lowerer.vector_expression(node, indices, axis, predicate, body, {})
    return lowerer.emit(body, 'arm_half_bits', 'vi32', predicate, value, storage=node.dtype.value)


def scalar_bits(lowerer, node, indices, axis, predicate, body):
    initial = lowerer.emit(body, 'arm_splat_i32', 'vi32', lowerer.const(body, 0, 'i32'))
    lane, accumulator, result = lowerer.value('i64'), lowerer.value('vi32'), lowerer.value('vi32')
    inner, active_body = [], []
    chosen = lowerer.emit(inner, 'arm_lane_predicate', 'vpred', predicate, lane)
    active = lowerer.emit(inner, 'arm_any', 'bool', chosen)
    coordinates = list(indices)
    if axis >= 0:
        coordinates[axis] = lowerer.binary(active_body, 'add', coordinates[axis], lane)
    value = lowerer.expression(node, tuple(coordinates), active_body, {})
    bits = lowerer.emit(active_body, 'arm_scalar_half_bits', 'i32', value)
    selected = lowerer.value('i32')
    inner.append(Instruction('if_value', selected,
        (active, bits, lowerer.const(inner, 0, 'i32')), body=active_body))
    vector = lowerer.emit(inner, 'arm_splat_i32', 'vi32', selected)
    update = lowerer.emit(inner, 'arm_integer_select', 'vi32', predicate, chosen, vector, accumulator)
    body.append(Instruction('reduce', result, (update,),
        {'iv': lane, 'acc': accumulator, 'extent': lowerer.lanes, 'initial': initial}, inner))
    return result
