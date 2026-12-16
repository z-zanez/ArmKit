"""Predicated reference snapshots without reordering caller-visible effects."""

import math
from contextvars import ContextVar

from .access_analysis import IndexIncrementAnalysis
from .integer import INTEGER_OPS
from .lowering import Instruction
from .reference_memory import VECTOR_TYPES, reference_instruction
from .reference_ranges import interval as _shape_interval, executable_mask


_scalar_literal_write = ContextVar('scalar_literal_write', default=False)


def validate_literal_write(validate, bundle):
    """Replay the older lowering when the recorded source differs."""
    try:
        return validate(bundle)
    except ValueError as error:
        if error.args != ('shared grid source differs from reconstructed source',):
            raise
    token = _scalar_literal_write.set(True)
    try:
        return validate(bundle)
    finally:
        _scalar_literal_write.reset(token)


def _safe_expression(lowerer, node, *, value_math=False):
    from .sve_half_memory import half_cast_frontier
    frontier = half_cast_frontier(lowerer, node) if value_math else None
    converted = None if frontier is None else frontier[0]
    pending, seen = [node], set()
    allowed = {'input', 'constant', 'arange', 'axis_extent', 'axis_indices',
               'reshape', 'transpose', 'index', 'broadcast_to', 'add', 'sub',
               'mul', 'lt', 'le', 'gt', 'ge', 'eq', 'ne', 'select',
               'logical_and', 'logical_or', 'logical_xor', 'logical_not', 'after'} | INTEGER_OPS
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if current in lowerer.materialized or current in lowerer.region_values:
            continue
        if (current.op == 'memory_token' and
                (current.args[0] in lowerer.materialized or current.args[0] in lowerer.region_values)):
            continue
        # Floating division is total (including IEEE exceptional values) and
        # can use the same predication as the surrounding reference operation.
        # Only stored values may introduce FP32 exp here. Index and mask
        # evaluation keep their existing contract; vector_expression supplies
        # the ordinary predicated SVE exp, including exceptional values.
        vector_exp = value_math and current.op == 'exp' and current.dtype.value == 'f32'
        if (value_math and current.op == 'constant_table'
                and current.shape == (1,) and current.dtype.value == 'f32'
                and not _scalar_literal_write.get()):
            continue
        half_cast = current is converted
        if (current.op not in allowed and
                not (current.op == 'div' and current.dtype.floating) and not vector_exp and not half_cast):
            return False
        # Metadata does not evaluate its reference operand.
        if current.op not in {'axis_extent', 'axis_indices'}:
            pending.extend(current.args)
    return True


def _reference_path(lowerer, reference):
    from .reference_views import reference_path
    source, chain = reference_path(reference, lowerer.reference_sources)
    if (source.op != 'buffer_input' or source not in lowerer.buffer_refs or
            lowerer.buffer_refs[source].kind != 'input' or len(chain) > 32):
        return None
    for value in (reference, *chain, source):
        if (any(type(size) is not int for size in value.shape) or
                not 0 < math.prod(value.shape) <= 2147483647):
            return None
    return source, chain


def _view_injective(chain):
    for view in chain:
        if view.op == 'buffer_broadcast_to':
            parent = (1,) * (len(view.shape) - len(view.args[0].shape)) + view.args[0].shape
            if any(size > before for size, before in zip(view.shape, parent)):
                return False
    return True


def _vector_bounds(lowerer, index, mask, count, body):
    limit = lowerer.emit(body, 'arm_splat_i32', 'vi32', lowerer.const(body, count, 'i32'))
    invalid = lowerer.emit(body, 'arm_integer_uge', 'vpred', mask, index, limit)
    return lowerer.emit(body, 'logical_not', 'bool', lowerer.emit(body, 'arm_any', 'bool', invalid))


def _runtime_unique(lowerer, index, predicate, lanes, body):
    """Guard a proven uniform INT32 increment against its additive period."""
    if lanes == 1:
        return lowerer.const(body, True, 'bool')
    values = []
    for lane in (0, 1):
        chosen = lowerer.emit(body, 'arm_lane_predicate', 'vpred', predicate, lowerer.const(body, lane))
        value = lowerer.emit(body, 'arm_extract', 'i32', chosen, index)
        values.append(lowerer.cast(body, value, 'i64'))
    difference = lowerer.binary(body, 'sub', values[1], values[0])
    # period >= lanes iff v2(step) <= 32 - ceil(log2(lanes)).
    mask = (1 << (33 - (lanes - 1).bit_length())) - 1
    low_bits = lowerer.emit(body, 'bit_and', 'i64', difference, lowerer.const(body, mask))
    return lowerer.emit(body, 'ne', 'bool', low_bits, lowerer.const(body, 0))


def _map_view_indices(lowerer, chain, index, mask, body, *, coordinates=None):
    """Carry logical coordinates across views; flatten only at shape barriers.

    All active indices have already been checked. Built-in views preserve their
    parent's bounded INT32 domain. Reshapes retain the flat index, not axis
    coordinates, so a geometry change is an explicit carry barrier.
    """
    from .indexing import index_map
    def constant(value):
        return lowerer.emit(body, 'arm_splat_i32', 'vi32', lowerer.const(body, value, 'i32'))
    def binary(op, a, b):
        return lowerer.emit(body, 'arm_integer_' + op, 'vi32', mask, a, b)
    def flatten(values, shape):
        result = constant(0)
        for coordinate, extent in zip(values, shape):
            result = binary('add', binary('mul', result, constant(extent)), coordinate)
        return result

    current_shape = chain[0].shape if chain else ()
    for view in chain:
        if view.op == 'buffer_reshape':
            if coordinates is not None and view.shape != view.args[0].shape:
                index = flatten(coordinates, current_shape)
                coordinates = None
            current_shape = view.args[0].shape
            continue
        if coordinates is None:
            coordinates, remaining = [], index
            for axis in reversed(range(len(view.shape))):
                extent = view.shape[axis]
                if extent == 1:
                    coordinates.append(constant(0))
                elif axis == 0:
                    coordinates.append(remaining)
                else:
                    quotient = binary('trunc_div', remaining, constant(extent))
                    coordinates.append(binary('sub', remaining, binary('mul', quotient, constant(extent))))
                    remaining = quotient
            coordinates.reverse()
        if view.op == 'buffer_index':
            mapped = []
            for axis, start, step in index_map(view.args[0].shape, view.attr('index')):
                coordinate = constant(start)
                if axis is not None:
                    term = coordinates[axis] if step == 1 else binary('mul', coordinates[axis], constant(step))
                    coordinate = term if start == 0 else binary('add', coordinate, term)
                mapped.append(coordinate)
        elif view.op == 'buffer_transpose':
            mapped = [None] * len(coordinates)
            for axis, source_axis in enumerate(view.attr('axes')):
                mapped[source_axis] = coordinates[axis]
        else:
            parent = view.args[0].shape
            mapped = [constant(0) if extent == 1 else coordinates[len(view.shape)-len(parent)+axis]
                      for axis, extent in enumerate(parent)]
        coordinates, current_shape = mapped, view.args[0].shape
    return flatten(coordinates, current_shape) if coordinates is not None else index


def _increments(lowerer):
    analysis = getattr(lowerer, '_reference_increments', None)
    if analysis is None:
        lowerer._reference_increments = analysis = IndexIncrementAnalysis()
    return analysis


def _operand_views(lowerer, node):
    """Immutable view frontiers; never look through a saved/effect result."""
    from .access_analysis import AccessAnalysis
    analysis = getattr(lowerer, '_access_analysis', None)
    if analysis is None:
        lowerer._access_analysis = analysis = AccessAnalysis()
    pending, seen, views = [node], set(), set()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        if len(seen) > 256:
            return frozenset()
        if value in lowerer.materialized or value in lowerer.region_values:
            continue
        if analysis.view(value) is not None:
            views.add(value)
            # Transpose lowering may request its underlying input view.
            if value.op == 'transpose':
                pending.append(value.args[0])
        elif value.op == 'after':
            pending.append(value.args[1])
        elif value.op not in {'axis_extent', 'axis_indices', 'memory_token', 'memory_anchor'}:
            pending.extend(value.args)
    return frozenset(views)


def vector_operand(lowerer, node, indices, axis, predicate, body):
    saved = getattr(lowerer, 'direct_read_views', ())
    lowerer.direct_read_views = frozenset(saved) | _operand_views(lowerer, node)
    try:
        return lowerer.vector_expression(node, indices, axis, predicate, body, {})
    finally:
        lowerer.direct_read_views = saved


def _version_operands(lowerer, body):
    from .access_versioning import version_affine_reads
    # Only immutable operand descriptors select a copy. Reference effects and
    # checks stay in order inside that copy; no reference value is speculated.
    return version_affine_reads(lowerer, body, descriptor_limit=3)


def _row_mask_parts(mask, analysis):
    """Separate pure AND terms constant along the vectorized row axis."""
    pending, guards, varying, seen = [mask], [], [], set()
    known, pruned = {}, False
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if len(seen) > 64:
            return (), mask
        if node.op == 'broadcast_to':
            pending.append(node.args[0])
        elif node.op == 'logical_and':
            pending.extend(reversed(node.args))
        elif (span := _shape_interval(node, known)) is not None and span.low == span.high == 1:
            pruned = True
        elif analysis.increment(node, len(node.shape) - 1) == 0:
            guards.append(node)
        else:
            varying.append(node)
    if not guards and not pruned:
        return (), mask
    from .ir import as_tensor
    remainder = as_tensor(True, 'bool')
    for node in varying:
        remainder = remainder & node
    return tuple(guards), remainder


def read_supported(lowerer, node):
    if (node.op != 'memory_read' or node.dtype.value not in VECTOR_TYPES or
            not node.shape or not math.prod(node.shape)):
        return False
    path = _reference_path(lowerer, node.args[1])
    if (path is None or
            not all(_safe_expression(lowerer, arg) for arg in node.args[2:])):
        return False
    return True


def read_vector(lowerer, node, coordinates, axis, pg, step, *, active_mask=None, snapshot=False):
    """Read at the original effect position; callers supply a prefix predicate."""
    source, chain = _reference_path(lowerer, node.args[1])
    remapped = any(view.op != 'buffer_reshape' for view in chain)
    active_body = []
    def operand(value, predicate, output):
        shift = len(node.shape) - len(value.shape)
        mapped = axis - shift if axis >= shift else -1
        return vector_operand(lowerer, value, coordinates[shift:], mapped, predicate, output)

    ranges = getattr(lowerer, 'reference_ranges', {})
    completed = lowerer.completed_capture_effect
    source_mask = executable_mask(node.args[-2], ranges, completed=completed)
    mask_node = source_mask if active_mask is None else executable_mask(active_mask,ranges,completed=completed)
    mask = operand(mask_node, pg, step)
    mask = lowerer.emit(step, 'arm_logical_and', 'vpred', pg, pg, mask)
    fallback_node = node.args[-1]
    if node.dtype.value in {'f16', 'bf16'}:
        from .sve_half_memory import read_value
        shift = len(node.shape) - len(fallback_node.shape)
        mapped = axis - shift if axis >= shift else -1
        fallback = read_value(lowerer, fallback_node, coordinates[shift:], mapped, pg, step)
    else:
        fallback = operand(fallback_node, pg, step)
    active = lowerer.emit(step, 'arm_any', 'bool', mask)
    analysis = _increments(lowerer)
    index_node = node.args[2]
    index_axis = axis - (len(node.shape) - len(index_node.shape))
    contiguous = (not remapped and index_axis >= 0 and
                  analysis.group_increment(index_node, index_axis, lowerer.lanes) == 1)
    from .reference_coordinates import logical_coordinates
    from .packed_tile_mask import total_mask as total_integer_expression
    digits = logical_coordinates(index_node, node.args[-2], node.args[1].shape) if remapped else None
    # Bounded digits prove the flat view domain. Omit its construction only if
    # the original expression cannot raise or introduce an unevaluated effect.
    # The full source mask remains valid inside the caller's extracted row guard.
    direct_coordinates = digits is not None and total_integer_expression(lowerer, index_node)
    from .reference_linear import unit_view
    linear = unit_view(lowerer,node,chain,digits,axis,analysis,snapshot=snapshot) if digits is not None else None
    physical_origin = None
    # A contiguous read needs a defined lane-zero origin even if it is masked.
    index = None if direct_coordinates else operand(index_node, pg if contiguous else mask, active_body)
    if remapped:
        if not direct_coordinates:
            from .atomic_memory import ATOMIC_BOUNDS_STATUS
            valid = _vector_bounds(lowerer, index, mask, math.prod(node.args[1].shape), active_body)
            active_body.append(Instruction('check', args=(valid,), attrs={'status': ATOMIC_BOUNDS_STATUS}))
        if linear is None:
            mapped = None if digits is None else tuple(operand(digit, mask, active_body) for digit in digits)
            index = _map_view_indices(lowerer, chain, index, mask, active_body, coordinates=mapped)
        else:
            # The proven physical increment also supplies fallback gather indices.
            physical,increment = linear
            shift = len(node.shape)-len(physical.shape)
            origin = lowerer.expression(physical,coordinates[shift:],active_body,{})
            index = lowerer.emit(active_body,'arm_index_i32','vi32',origin,
                                 lowerer.const(active_body,increment,'i32'))
            physical_origin = lowerer.cast(active_body,origin,'i64')
    extra = ()
    attrs = {'input': lowerer.buffer_refs[source].slot, 'storage': node.dtype.value}
    from .masked_bounds import in_bounds
    if remapped or in_bounds(index_node, node.args[-2], math.prod(source.shape)):
        # Remapped reads checked or proved their logical view domain above.
        # Valid built-in views map into each parent's domain; _reference_path
        # bounds every intermediate shape to INT32, so mapping cannot overflow.
        attrs['in_bounds'] = True
    if contiguous:
        attrs['contiguous'] = True
        from .masked_bounds import prefix_mask
        prefix = prefix_mask(source_mask, axis-len(node.shape)+len(source_mask.shape), analysis)
        if prefix:
            # Nonempty prefix masks include lane zero. Its checked/proven index
            # is therefore a valid pointer origin, even when later lanes mask off.
            attrs['origin_in_bounds'] = True
        from .packed_tile_mask import total_mask as total_integer_expression
        readable = tuple(n for n in lowerer.kernel.inputs if n.op == 'input' and not n.shape)
        if prefix or total_integer_expression(lowerer, index_node, readable_scalars=readable):
            # Evaluate the same lane-zero INT32 expression directly, preserving
            # modular arithmetic. A non-prefix mask does not prove a valid
            # pointer: the existing origin guard and gather fallback remain.
            shift = len(node.shape)-len(index_node.shape)
            origin = lowerer.expression(index_node, coordinates[shift:], active_body, {})
        else:
            first = lowerer.emit(active_body, 'arm_predicate', 'vpred', lowerer.const(active_body, 1))
            origin = lowerer.emit(active_body, 'arm_extract', 'i32', first, index)
        extra = (lowerer.cast(active_body, origin, 'i64'),)
    elif linear is not None:
        extra = (physical_origin,)
        attrs['contiguous'] = True
        if linear[1] == -1:
            attrs['reverse'] = True
            from .reference_linear import reverse_window
            # Only matrix snapshots qualify: standalone SVE complete calls
            # regress when the same window branch is removed.
            if (snapshot and getattr(lowerer, 'matrix_schedule', None) is not None
                    and reverse_window(analysis, linear[0], axis-len(node.shape)+len(linear[0].shape),
                                       lowerer.lanes, math.prod(source.shape))):
                attrs['reverse_window'] = True
    dtype = VECTOR_TYPES[node.dtype.value]
    loaded, result = lowerer.value(dtype), lowerer.value(dtype)
    active_body.append(Instruction('reference_vector_read', loaded,
        (mask, index, fallback, *extra), attrs))
    step.append(Instruction('if_value', result, (active, loaded, fallback), body=active_body))
    return result


def lower_read(lowerer, node):
    """Return None for unsupported accesses; ordinary lowering keeps ordering."""
    if not read_supported(lowerer, node):
        return None
    body = []
    lowerer.expression(node.args[0], (), body, {})
    from .packing_scalars import retain
    with retain(lowerer, node, body):
        body += _read_snapshot(lowerer, node)
    return _version_operands(lowerer, body)


def _read_snapshot(lowerer, node):
    body, rows, step = [], [], []
    from .compact_snapshot import reserve
    if not reserve(lowerer, node):
        lowerer.reserve_materialized(node)
    body.append(lowerer.workspace_begin(node))
    row, chunk = lowerer.value('i64'), lowerer.value('i64')
    coordinates = lowerer.unravel(node.shape[:-1], row, rows)
    column = lowerer.binary(step, 'mul', chunk, lowerer.const(step, lowerer.lanes))
    coordinates = (*coordinates, column)
    pg = lowerer.emit(step, 'arm_predicate', 'vpred',
        lowerer.binary(step, 'sub', lowerer.const(step, node.shape[-1]), column))
    mask_node = executable_mask(node.args[-2], getattr(lowerer, 'reference_ranges', {}),
                                completed=lowerer.completed_capture_effect)
    guards, row_mask = _row_mask_parts(mask_node, _increments(lowerer))
    guard = None
    cache = {}
    if guards:
        position = (*coordinates[:-1], lowerer.const(rows, 0))
        for term in guards:
            projected = lowerer.broadcast_indices(rows, position, term.shape)
            condition = lowerer.expression(term, projected, rows, cache)
            guard = condition if guard is None else lowerer.emit(rows, 'logical_and', 'bool', guard, condition)
    if guard is None:
        result = read_vector(lowerer, node, coordinates, len(node.shape)-1, pg, step,
                             active_mask=row_mask, snapshot=True)
    else:
        # Inactive rows still overwrite the snapshot with the fallback value.
        active_body = []
        loaded = read_vector(lowerer, node, coordinates, len(node.shape)-1, pg,
                             active_body, active_mask=row_mask, snapshot=True)
        fallback = node.args[-1]
        shift = len(node.shape)-len(fallback.shape)
        if node.dtype.value in {'f16', 'bf16'}:
            from .sve_half_memory import read_value
            otherwise = read_value(lowerer, fallback, coordinates[shift:], len(fallback.shape)-1, pg, step)
        else:
            otherwise = vector_operand(lowerer, fallback, coordinates[shift:], len(fallback.shape)-1, pg, step)
        result = lowerer.value(loaded.dtype)
        step.append(Instruction('if_value', result, (guard, loaded, otherwise), body=active_body))
    storage = lowerer.materialized[node][1]
    if node.dtype.value == 'bool':
        result = lowerer.emit(step, 'arm_predicate_to_integer', 'vi32', pg, result)
    if storage in {'f16', 'bf16'}:
        bits = lowerer.emit(step, 'arm_half_bits', 'vi32', pg, result, storage=storage)
        offset = lowerer.materialized_offset(node, coordinates, step)
        offset = lowerer.binary(step, 'idiv', offset, lowerer.const(step, 2))
        step.append(Instruction('arm_workspace_store_half_bits', args=(pg, offset, bits)))
    else:
        from .fp32_panel_reads import snapshot_offset
        offset = snapshot_offset(lowerer, node, coordinates, step)
        if offset is None:
            offset = lowerer.linear_offset(node.shape, coordinates, step,
                                           lowerer.materialized[node][0] // 4)
        step.append(Instruction('arm_workspace_store' if storage == 'f32'
                                else 'arm_workspace_store_i32', args=(pg, offset, result)))
    rows.append(Instruction('for', attrs={'iv': chunk,
        'extent': (node.shape[-1] + lowerer.lanes - 1) // lowerer.lanes}, body=step))
    body.append(Instruction('for', attrs={'iv': row, 'extent': math.prod(node.shape[:-1])}, body=rows))
    return body


def lower_write(lowerer, node):
    """Batch unique, in-bounds writes; preserve prefix writes on a bad chunk."""
    from .source_memory import memory_shape
    if node.op != 'memory_write' or node.args[1].dtype.value not in VECTOR_TYPES:
        return None
    shape = memory_shape(node.args[2:])
    if not shape or not math.prod(shape):
        return None
    path = _reference_path(lowerer, node.args[1])
    index_node = node.args[2]
    analysis, axis = _increments(lowerer), len(index_node.shape) - 1
    lanes = min(lowerer.lanes, shape[-1])
    unique = analysis.unique_lanes(index_node, axis, lanes, group_size=lowerer.lanes)
    dynamic_unique = (not unique and analysis.increment(index_node, axis) is None
                      and analysis.has_uniform_increment(index_node, axis))
    if (path is None or not _view_injective(path[1]) or
            not (unique or dynamic_unique) or
            not all(_safe_expression(lowerer, arg, value_math=(position == 3))
                    for position, arg in enumerate(node.args[2:], 2))):
        return None
    source, chain = path
    remapped = any(view.op != 'buffer_reshape' for view in chain)
    contiguous = not remapped and analysis.group_increment(index_node, axis, lowerer.lanes) == 1
    dtype, count = source.dtype.value, math.prod(node.args[1].shape)
    reference = lowerer.buffer_refs[source]
    body, rows, step, active_body = [], [], [], []
    lowerer.expression(node.args[0], (), body, {})
    from .sve_half_memory import half_cast_frontier
    frontier = half_cast_frontier(lowerer, node.args[3])
    half_conversion = frontier is not None and frontier[0].dtype.value == 'f16'
    prefix = body if half_conversion else []
    if half_conversion:
        body = []
    row, chunk = lowerer.value('i64'), lowerer.value('i64')
    coordinates = lowerer.unravel(shape[:-1], row, rows)
    column = lowerer.binary(step, 'mul', chunk, lowerer.const(step, lowerer.lanes))
    coordinates = (*coordinates, column)
    pg = lowerer.emit(step, 'arm_predicate', 'vpred',
        lowerer.binary(step, 'sub', lowerer.const(step, shape[-1]), column))

    def operand(value, predicate, output):
        shift = len(shape) - len(value.shape)
        return vector_operand(lowerer, value, coordinates[shift:], len(value.shape) - 1,
                              predicate, output)

    guard_terms, row_mask = _row_mask_parts(node.args[-2], _increments(lowerer))
    guard = None
    guard_coordinates = (*coordinates[:-1], lowerer.const(rows, 0)) if guard_terms else ()
    guard_cache = {}
    for term in guard_terms:
        projected = lowerer.broadcast_indices(rows, guard_coordinates, term.shape)
        condition = lowerer.expression(term, projected, rows, guard_cache)
        guard = condition if guard is None else lowerer.emit(rows, 'logical_and', 'bool', guard, condition)
    mask = operand(row_mask, pg, step)
    mask = lowerer.emit(step, 'arm_logical_and', 'vpred', pg, pg, mask)
    active = lowerer.emit(step, 'arm_any', 'bool', mask)
    index = operand(index_node, pg, active_body)
    half = dtype in {'f16', 'bf16'}
    if half:
        from .sve_half_memory import store_bits
        value_node = node.args[3]
        shift = len(shape) - len(value_node.shape)
        value = store_bits(lowerer, value_node, coordinates[shift:], len(value_node.shape) - 1, mask, active_body)
    else:
        value = operand(node.args[3], mask, active_body)
    from .masked_bounds import in_bounds
    proven = not remapped and in_bounds(index_node, node.args[-2], count)
    valid = lowerer.const(active_body, True, 'bool') if proven else _vector_bounds(lowerer, index, mask, count, active_body)
    runtime_unique = None
    if dynamic_unique:
        runtime_unique = _runtime_unique(lowerer, index, pg, lanes, active_body)
        if not remapped:
            valid = lowerer.emit(active_body, 'logical_and', 'bool', valid, runtime_unique)
    if not contiguous:
        fast = []
        if remapped:
            from .reference_coordinates import logical_coordinates
            digits = logical_coordinates(index_node, node.args[-2], node.args[1].shape)
            initial = None if digits is None else tuple(operand(digit, mask, fast) for digit in digits)
            mapped = _map_view_indices(lowerer, chain, index, mask, fast, coordinates=initial)
        else:
            mapped = index
        fast.append(Instruction('reference_vector_write', args=(mask, mapped, value),
            attrs={'input': reference.slot, 'storage': dtype, 'unique': True}))
        direct = valid
    else:
        from .masked_bounds import prefix_mask
        origin_proven = prefix_mask(row_mask, len(row_mask.shape)-1, analysis)
        if origin_proven:
            origin = lowerer.expression(index_node, coordinates[len(shape)-len(index_node.shape):], active_body, {})
            origin = lowerer.cast(active_body, origin, 'i64')
            # The fast branch already proves every active index in bounds.
            # Its nonempty prefix mask includes the scalar origin at lane zero.
            direct = valid
        else:
            first = lowerer.emit(active_body, 'arm_predicate', 'vpred', lowerer.const(active_body, 1))
            origin = lowerer.cast(active_body,
                lowerer.emit(active_body, 'arm_extract', 'i32', first, index), 'i64')
            starts_inside = lowerer.emit(active_body, 'logical_and', 'bool',
                lowerer.emit(active_body, 'ge', 'bool', origin, lowerer.const(active_body, 0)),
                lowerer.emit(active_body, 'lt', 'bool', origin, lowerer.const(active_body, count)))
            direct = lowerer.emit(active_body, 'logical_and', 'bool', valid, starts_inside)
        fast = [Instruction('reference_vector_write', args=(mask, index, value, origin),
            attrs={'input': reference.slot, 'storage': dtype, 'contiguous': True})]
        if origin_proven:
            fast[0].attrs['origin_in_bounds'] = True

    # Entering the fast branch proves every active logical index valid.
    # Built-in view mappings preserve that fact in root storage. Contiguous
    # stores also require a valid origin in direct, even for non-prefix masks.
    for instruction in fast:
        if instruction.op == 'reference_vector_write':
            instruction.attrs['in_bounds'] = True
            if instruction.attrs.get('contiguous'):
                instruction.attrs['origin_in_bounds'] = True

    # Keep the original lane order on failure: valid earlier stores are visible.
    raw = (lowerer.emit(active_body, 'arm_predicate_to_integer', 'vi32', mask, value)
           if dtype == 'bool' else value)
    def ordered_stores(indices, map_view):
        ordered, store_body = [], []
        lane = lowerer.value('i64')
        chosen = lowerer.emit(ordered, 'arm_lane_predicate', 'vpred', mask, lane)
        present = lowerer.emit(ordered, 'arm_any', 'bool', chosen)
        scalar_index = lowerer.cast(store_body,
            lowerer.emit(store_body, 'arm_extract', 'i32', chosen, indices), 'i64')
        if map_view:
            from .reference_views import lower_address
            _, scalar_index = lower_address(lowerer, node.args[1], scalar_index, store_body)
        if half:
            position = (*coordinates[:-1], lowerer.binary(store_body, 'add', coordinates[-1], lane))
            position = lowerer.broadcast_indices(store_body, position, node.args[3].shape)
            scalar_value = lowerer.expression(node.args[3], position, store_body, {})
        else:
            scalar_value = lowerer.emit(store_body, 'arm_extract',
                'f32' if dtype == 'f32' else 'i32', chosen, raw)
            scalar_value = lowerer.cast(store_body, scalar_value, dtype)
        store_body.append(reference_instruction('write', scalar_index, scalar_value, buffer=reference))
        ordered.append(Instruction('if', args=(present,), body=store_body))
        return [Instruction('for', attrs={'iv': lane, 'extent': lowerer.lanes}, body=ordered)]

    slow = ordered_stores(index, remapped)
    if dynamic_unique and remapped:
        # Valid duplicates can share vector view mapping while stores stay in
        # lane order. Invalid chunks retain the original per-lane view checks.
        scatter = fast.pop()
        fast.append(Instruction('if_values', args=(runtime_unique,),
            attrs={'results': (), 'then_count': 1}, body=[scatter] + ordered_stores(mapped, False)))
    active_body.append(Instruction('if_values', args=(direct,),
        attrs={'results': (), 'then_count': len(fast)}, body=fast + slow))
    step.append(Instruction('if', args=(active,), body=active_body))
    chunks = Instruction('for', attrs={'iv': chunk,
        'extent': (shape[-1] + lowerer.lanes - 1) // lowerer.lanes}, body=step)
    chunk_body = None
    if half and contiguous:
        from .paired_half_store import pair_write_rows
        chunk_body = pair_write_rows(lowerer, node, shape, coordinates[:-1], chunks,
                                    count=count, analysis=analysis, row_mask=row_mask, reference=reference)
    chunk_body = [chunks] if chunk_body is None else chunk_body
    rows.extend(chunk_body if guard is None else [Instruction('if', args=(guard,), body=chunk_body)])
    body.append(Instruction('for', attrs={'iv': row, 'extent': math.prod(shape[:-1])}, body=rows))
    if half_conversion:
        from .lowering import Lowerer
        # Scalar FCVT observes FPCR.AHP; SVE FCVT always uses IEEE FP16.
        # Evaluate dependencies once, then keep the original scalar operation
        # for the alternative format without changing the caller's FPCR.
        scalar = Lowerer.lower_masked_memory(lowerer, node)
        guard = lowerer.emit(prefix, 'arm_fp16_ieee_guard', 'bool')
        prefix.append(Instruction('if_values', args=(guard,),
                                 attrs={'results': (), 'then_count': len(body)}, body=body+scalar))
        body = prefix
    lowerer.region_values[node] = lowerer.const(body, 0, 'i32')
    return _version_operands(lowerer, body)
