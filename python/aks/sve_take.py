"""Predicated indexed-axis loads from materialized multidimensional values."""

from .lowering import Instruction


def indexed_expression(lowerer, node, coordinates, axis, predicate, body, cache):
    """Evaluate a pointwise producer at indexed coordinates with one vector gather."""
    source, indices = node.args
    if (axis != 0 or node.attr('axis') != 0 or source.op == 'input'
            or len(source.shape) != 1 or len(indices.shape) != 1):
        return None
    from .static_indices import in_bounds
    if not in_bounds(indices, source.shape[0]):
        return None
    pure = {'add', 'sub', 'mul', 'cast', 'lt', 'le', 'gt', 'ge', 'eq', 'ne',
            'logical_not', 'logical_or', 'logical_and', 'logical_xor', 'select'}
    seen, pending, leaf = set(), [source], None
    while pending:
        term = pending.pop()
        if term in seen:
            continue
        seen.add(term)
        if term in lowerer.materialized or term in lowerer.region_values:
            return None
        if term.op == 'constant' and not term.shape:
            continue
        if term.shape != source.shape:
            return None
        if term.op == 'input':
            if leaf is not None or term.dtype.value not in {'i8', 'u8', 'i32', 'f32'}:
                return None
            leaf = term
        elif term.op in pure and term.dtype.value in {'i8', 'u8', 'i32', 'bool', 'f32'}:
            pending.extend(term.args)
        else:
            return None
    if leaf is None:
        return None
    gather = leaf.take(indices, axis=0)
    if gather.op != 'take':
        return None
    from .ir import _rebuild
    rewritten = {leaf: gather}
    def substitute(term):
        if term not in rewritten:
            rewritten[term] = term if term.op == 'constant' else _rebuild(
                term.op, tuple(substitute(arg) for arg in term.args), dict(term.attrs), term.dtype)
        return rewritten[term]
    return lowerer.vector_expression(substitute(source), coordinates, axis, predicate, body, cache)


def _masked_run(index, extent):
    """Prove that selected lanes form a unit-stride run with a constant fallback."""
    if index.op != 'select' or len(index.shape) != 1 or index.dtype.value != 'i32':
        return None
    mask, term, other = index.args
    if (mask.shape != index.shape or other.op != 'constant' or other.shape
            or not 0 <= other.attr('value') < extent):
        return None
    delta = 0
    while term.op in {'add', 'sub', 'select'}:
        if term.op == 'select':
            if term.args[0] is not mask or term.args[2].op != 'constant':
                return None
            term = term.args[1]
        else:
            left, right = term.args
            if right.op != 'constant' or right.shape:
                return None
            delta += right.attr('value') if term.op == 'add' else -right.attr('value')
            term = left
    if term.op != 'arange' or term.attr('step') != 1 or term.shape != index.shape:
        return None
    delta += term.attr('start')
    if not 0 <= delta < extent or delta + index.shape[0] > 2**31:
        return None
    from .static_indices import in_bounds
    if in_bounds(index, extent):
        return mask, delta, other.attr('value')
    return None


def _read_run(driver, leaf, start, position, plan, extent, predicate, body, cache):
    mask, delta, fallback = plan
    valid = driver.vector_expression(mask, (position,), 0, predicate, body, cache)
    active = driver.emit(body, 'arm_logical_and', 'vpred', predicate, predicate, valid)
    # A fully inactive final vector may start beyond the end. Keep even the
    # base pointer inside the row, including in generated C.
    first = driver.binary(body, 'add', position, driver.const(body, delta))
    inside = driver.binary(body, 'lt', first, driver.const(body, extent), 'bool')
    safe = driver.emit(body, 'select', 'i64', inside, first, driver.const(body, 0))
    address = driver.binary(body, 'add', start, safe)
    offset = driver.binary(body, 'add', start, driver.const(body, fallback))
    storage, arg = leaf.dtype.value, driver.inputs[leaf]
    scalar, vector, splat = (('f32', 'vf32', 'arm_splat') if leaf.dtype.floating else
                             ('i32', 'vi32', 'arm_splat_i32'))
    base = driver.emit(body, 'load', storage, offset, input=arg)
    other = driver.emit(body, splat, vector, driver.cast(body, base, scalar))
    lanes = driver.emit(body, 'arm_index_i32', 'vi32', driver.const(body, 0, 'i32'),
                        driver.const(body, 1, 'i32'))
    return driver.emit(body, 'arm_gather', vector, active, lanes, other, driver.const(body, 1),
                       address, input=arg, storage=storage, affine_view=True, unit_stride=True,
                       index_extent=driver.lanes)


def _grid_field(driver, leaf, index, position, start, extent, predicate, body, cache):
    """Lower a proven two-field stream without forming per-lane gather indices."""
    if (leaf.dtype.value not in {'i32', 'f32'} or index.op != 'reshape'
            or index.dtype.value != 'i32' or len(index.shape) != 1):
        return None
    term = index.args[0]
    coords = cache.get(('row-grid', position.name, predicate.name, term.shape))
    if coords is None:
        return None
    from .reference_ranges import interval
    facts = {}
    if term.op == 'select':
        mask = interval(term.args[0], facts, {})
        if mask is None or mask.low != 1:
            return None
        term = term.args[1]
    bounds = interval(term, facts, {})
    if bounds is None or bounds.low < 0 or bounds.high >= extent:
        return None
    from .sve_reference import _increments
    if (term.shape != index.args[0].shape or len(term.shape) != 2
            or _increments(driver).increment(term, 1) != 2):
        return None
    # Align both fields on the same stream origin. Never fetch an extra
    # element beyond the validated input, including the last active lane.
    field = bounds.low % 2
    if bounds.high + 1 - field >= extent:
        if not bounds.low:
            return None
        field = 1
    first = driver.cast(body, driver.expression(term, coords, body, {}), 'i64')
    if field:
        first = driver.binary(body, 'sub', first, driver.const(body, field))
    address = driver.binary(body, 'add', start, first)
    dtype = 'vf32' if leaf.dtype.floating else 'vi32'
    return driver.emit(body, 'arm_load_field', dtype, predicate, address,
                       input=driver.inputs[leaf], field=field)


def indexed_input(lowerer, node, coordinates, axis, predicate, body, cache):
    source, indexed = node.args
    selected = node.attr('axis')
    if (axis < selected or selected != len(source.shape)-1 or not indexed.shape
            or source.dtype.value not in {'f32', 'i32', 'i8', 'u8', 'bf16', 'f16'}
            or source in lowerer.materialized or source in lowerer.region_values
            or lowerer.schedule.matrix_engine != 'sve'):
        return None
    leaf = source.args[0] if source.op == 'reshape' else source
    extent = source.shape[selected]
    if (leaf.op != 'input' or leaf not in lowerer.inputs or leaf in lowerer.region_values
            or leaf in lowerer.materialized or type(extent) is not int or not 1 < extent < 2**31):
        return None
    split, size = len(leaf.shape), 1
    while split and size < extent:
        split -= 1
        size *= leaf.shape[split]
    if size != extent:
        return None
    row = lowerer.linear_offset(source.shape[:selected], coordinates[:selected], body)
    prefix = lowerer.unravel(leaf.shape[:split], row, body)
    start = lowerer.view_offset(leaf, prefix + (lowerer.const(body, 0),) * (len(leaf.shape)-split), body)
    axes = [i for i in range(split, len(leaf.shape)) if leaf.shape[i] != 1]
    stride = lowerer.view_stride(leaf, axes[-1], body)
    guard = None
    if len(axes) > 1:
        expected = 1
        for dim in reversed(axes):
            matches = lowerer.binary(body, 'eq', lowerer.view_stride(leaf, dim, body),
                                     lowerer.const(body, expected), 'bool')
            guard = matches if guard is None else lowerer.binary(body, 'and', matches, guard, 'bool')
            expected *= leaf.shape[dim]
        stride = lowerer.const(body, 1)
    run = _masked_run(indexed, extent) if axis == selected else None
    if run is not None:
        direct = []
        loaded = _read_run(lowerer, leaf, start, coordinates[selected], run, extent,
                           predicate, direct, dict(cache))
        if guard is None:
            guard = lowerer.binary(body, 'eq', stride, lowerer.const(body, 1), 'bool')
        fallback = []
        other = lowerer.scalar_lanes(node, coordinates, axis, predicate, fallback)
        result = lowerer.value(loaded.dtype)
        body.append(Instruction('if_values', args=(guard, loaded, other),
                                attrs={'results': (result,), 'then_count': len(direct)}, body=direct+fallback))
        return result
    direct = body if guard is None else []
    if guard is not None and axis == selected:
        field = _grid_field(lowerer, leaf, indexed, coordinates[selected], start,
                            extent, predicate, direct, cache)
        if field is not None:
            fallback = []
            other = lowerer.scalar_lanes(node, coordinates, axis, predicate, fallback)
            result = lowerer.value(field.dtype)
            body.append(Instruction('if_values', args=(guard, field, other),
                                    attrs={'results': (result,), 'then_count': len(direct)},
                                    body=direct+fallback))
            return result
    pos = lowerer.vector_expression(indexed, coordinates[selected:], axis-selected, predicate, direct,
                                    cache if guard is None else dict(cache))
    from .static_indices import in_bounds
    active = predicate
    if not in_bounds(indexed, extent):
        for op, limit in (('ge', 0), ('lt', extent)):
            bound = lowerer.emit(direct, 'arm_splat_i32', 'vi32', lowerer.const(direct, limit, 'i32'))
            valid = lowerer.emit(direct, 'arm_integer_'+op, 'vpred', active, pos, bound)
            active = lowerer.emit(direct, 'arm_logical_and', 'vpred', active, active, valid)
    floating = source.dtype.floating
    vector, scalar = ('vf32', 'f32') if floating else ('vi32', 'i32')
    zero = lowerer.emit(direct, 'arm_splat' if floating else 'arm_splat_i32', vector,
                        lowerer.const(direct, 0, scalar))
    loaded = lowerer.emit(direct, 'arm_gather', vector, active, pos, zero, stride, start,
                          input=lowerer.inputs[leaf], storage=source.dtype.value, input_offset=True,
                          zero_fallback=True, index_extent=extent)
    if guard is None:
        return loaded
    fallback = []
    other = lowerer.scalar_lanes(node, coordinates, axis, predicate, fallback)
    result = lowerer.value(vector)
    body.append(Instruction('if_values', args=(guard, loaded, other),
                            attrs={'results': (result,), 'then_count': len(direct)}, body=direct+fallback))
    return result


def materialized_take(lowerer,node,coordinates,axis,predicate,body,cache):
    source,indexed = node.args
    selected = node.attr('axis')
    if (source not in lowerer.materialized or source in lowerer.filling_materialized
            or len(indexed.shape)!=1 or selected!=len(source.shape)-1
            or axis!=selected or node.dtype.value not in {'f32','i32'}):
        return None
    base,storage = lowerer.materialized[source]
    if storage!=node.dtype.value:
        return None
    extent = source.shape[selected]
    if type(extent) is not int or extent>=2**31:
        return None
    integer = node.dtype.value=='i32'
    vector = 'vi32' if integer else 'vf32'
    fallback = lowerer.emit(body,'arm_splat_i32' if integer else 'arm_splat',vector,
                           lowerer.const(body,0,'i32' if integer else 'f32'))
    if extent==0:
        return fallback
    indices = lowerer.vector_expression(indexed,(coordinates[selected],),0,predicate,body,cache)
    zero = lowerer.emit(body,'arm_splat_i32','vi32',lowerer.const(body,0,'i32'))
    limit = lowerer.emit(body,'arm_splat_i32','vi32',lowerer.const(body,extent,'i32'))
    low = lowerer.emit(body,'arm_integer_ge','vpred',predicate,indices,zero)
    high = lowerer.emit(body,'arm_integer_lt','vpred',predicate,indices,limit)
    valid = lowerer.emit(body,'arm_logical_and','vpred',predicate,low,high)
    row = coordinates[:-1]+(lowerer.const(body,0),)
    offset = lowerer.linear_offset(source.shape,row,body)
    address = lowerer.binary(body,'add',lowerer.workspace_base(body,base),
                            lowerer.binary(body,'mul',offset,lowerer.const(body,4)))
    return lowerer.emit(body,'arm_gather',vector,valid,indices,fallback,
                        lowerer.const(body,1),address,dynamic_workspace=True,
                        memory_storage=storage,storage=node.dtype.value,index_extent=extent)

def proven_take(lowerer, token, value):
    if token.op != 'assertion' or value.op != 'take' or value in lowerer.materialized:
        return False
    proof = token.args[1]
    index = value.args[1]
    return (proof.op == 'bounds_check' and proof.attr('operation') == 'take'
            and proof.args == value.args and proof.attr('axis') == value.attr('axis')
            and index in lowerer.kernel.inputs and index not in lowerer.materialized
            and not any(n.op == 'buffer_input' for n in lowerer.kernel.inputs))


def row_take(lowerer, node, coordinates, axis, predicate, body, *, proven=False):
    """Share one checked indirect coordinate when vector lanes traverse a source row."""
    source, indexed = node.args
    selected = node.attr('axis')
    rank = len(indexed.shape)
    if (source not in lowerer.inputs or source in lowerer.region_values
            or source in lowerer.materialized or axis < selected + rank
            or source.dtype.value not in ('f32', 'f16', 'bf16', 'i32', 'i8', 'u8')):
        return None
    source_axis = axis - rank + 1
    if source_axis != len(source.shape) - 1:
        return None
    integer = not source.dtype.floating
    scalar, vector = ('i32', 'vi32') if integer else ('f32', 'vf32')
    zero = lowerer.emit(body, 'arm_splat_i32' if integer else 'arm_splat', vector,
                        lowerer.const(body, 0, scalar))
    if not source.shape[selected]:
        return zero
    active = lowerer.emit(body, 'arm_any', 'bool', predicate)
    check, read = [], []
    offset = lowerer.expression(indexed, coordinates[selected:selected + rank], check, {})
    offset = lowerer.cast(check, offset, 'i64')
    location = coordinates[:selected] + (offset,) + coordinates[selected + rank:]
    # Indirection changes the base, while lanes retain the input's signed stride.
    source_offset = lowerer.view_offset(source, location, read)
    stride = lowerer.view_stride(source, source_axis, read)
    lanes = lowerer.emit(read, 'arm_index_i32', 'vi32', lowerer.const(read, 0, 'i32'),
                         lowerer.const(read, 1, 'i32'))
    loaded = lowerer.emit(read, 'arm_gather', vector, predicate, lanes, zero, stride, source_offset,
                          input=lowerer.inputs[source], storage=source.dtype.value,
                          affine_view=True, index_extent=lowerer.lanes)
    from .static_indices import in_bounds
    if proven or in_bounds(indexed, source.shape[selected]):
        check.extend(read)
        guarded = loaded
    else:
        low = lowerer.emit(check, 'ge', 'bool', offset, lowerer.const(check, 0))
        high = lowerer.emit(check, 'lt', 'bool', offset, lowerer.const(check, source.shape[selected]))
        valid = lowerer.emit(check, 'and', 'bool', low, high)
        guarded = lowerer.value(vector)
        check.append(Instruction('if_value', guarded, (valid, loaded, zero), body=read))
    result = lowerer.value(vector)
    body.append(Instruction('if_value', result, (active, guarded, zero), body=check))
    return result
