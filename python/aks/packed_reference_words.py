"""Read adjacent low-precision elements directly in matrix operand words."""
import math

from .lowering import Instruction


def word_format(dtype):
    terms = {'i8': 4, 'f16': 2, 'bf16': 2}[dtype]
    return terms, {'storage': dtype, 'packed_word' if dtype == 'i8' else 'packed_pair': True}


def _mask_invariant(analysis, node, axis, memo):
    key = node, axis
    if key in memo:
        return memo[key]
    if len(memo) >= 128:
        return False
    memo[key] = False
    if analysis.increment(node, axis) == 0:
        result = True
    else:
        span = analysis._value_range(node)
        result = span is not None and span.low == span.high
        if not result and node.op in {'logical_and', 'logical_or', 'logical_xor', 'logical_not'}:
            result = all(_mask_invariant(analysis, arg, axis-len(node.shape)+len(arg.shape), memo)
                         for arg in node.args)
        elif not result and node.op == 'broadcast_to':
            arg = node.args[0]
            result = _mask_invariant(analysis, arg, axis-len(node.shape)+len(arg.shape), memo)
    memo[key] = result
    return result


def _mask_scalars(driver, mask):
    pending, seen, scalars = [mask], set(), set()
    eager = {'add', 'sub', 'mul', 'lt', 'le', 'gt', 'ge', 'eq', 'ne',
             'logical_and', 'logical_or', 'logical_xor', 'logical_not',
             'broadcast_to', 'reshape', 'transpose', 'cast'}
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if len(seen) > 128:
            return ()
        if node in driver.materialized or node in driver.region_values:
            continue
        if node.op == 'input' and not node.shape and node in driver.kernel.inputs:
            scalars.add(node)
        elif node.op in eager:
            pending.extend(node.args)
        elif node.op == 'after' and driver.completed_capture_effect(node.args[0]):
            pending.append(node.args[1])
    return tuple(scalars)


def _physical_read(driver, read, source, chain):
    from .ir import Tensor
    from .packed_tile_mask import total_mask
    from .reference_coordinates import logical_coordinates
    from .reference_linear import physical_index
    # Mask evaluation precedes the active index: only its unconditional scalar
    # reads may be omitted when rebuilding a proven physical address.
    scalars = _mask_scalars(driver, read.args[-2])
    if not total_mask(driver, read.args[2], readable_scalars=scalars):
        return None
    digits = logical_coordinates(read.args[2], read.args[-2], read.args[1].shape)
    physical = physical_index(chain, digits)
    if physical is None or not total_mask(driver, physical, readable_scalars=scalars):
        return None
    return Tensor(read.op, read.type,
                  (read.args[0], source, physical, *read.args[3:]), read.attrs)


def plan(driver, operand, axis):
    from .sve_reference import _increments, _reference_path, read_supported
    read = driver.packing_read
    if read is None or read.dtype.value not in {'i8', 'f16', 'bf16'} or not read_supported(driver, read):
        return None
    source, chain = _reference_path(driver, read.args[1])
    terms, _ = word_format(read.dtype.value)
    if not terms <= math.prod(source.shape) <= min(2147483647, 2**31 // (4//terms)):
        return None
    fallback = read.args[-1]
    if (fallback.op != 'constant' or fallback.attr('value') != 0
            or math.copysign(1, fallback.attr('value')) < 0):
        return None
    value, mapping = operand, list(range(len(operand.shape)))
    while value is not read:
        if value.op == 'transpose':
            mapped = [None] * len(value.shape)
            for index, parent in enumerate(value.attr('axes')):
                mapped[parent] = mapping[index]
            mapping = mapped
        elif value.op == 'reshape':
            parent = value.args[0]
            if tuple(s for s in value.shape if s != 1) != tuple(s for s in parent.shape if s != 1):
                return None
            varying = iter(index for index, size in zip(mapping, value.shape) if size != 1)
            mapping = [next(varying) if size != 1 else None for size in parent.shape]
        else:
            return None
        value = value.args[0]
    reduction = 1-axis
    if reduction not in mapping:
        return None
    reduction_axis = mapping.index(reduction)
    if any(view.op != 'buffer_reshape' for view in chain):
        read = _physical_read(driver, read, source, chain)
        if read is None:
            return None
    analysis = _increments(driver)
    index, mask = read.args[2], read.args[-2]
    if (analysis.increment(index, reduction_axis-len(read.shape)+len(index.shape)) != 1
            or not _mask_invariant(analysis, mask, reduction_axis-len(read.shape)+len(mask.shape), {})):
        return None
    return read, source, mapping, mapping.index(axis) if axis in mapping else -1


def emit(driver, selected, axis, outer, group, first_k, pg, body):
    from .masked_bounds import in_bounds
    from .sve_reference import vector_operand
    read, source, mapping, vector_axis = selected
    terms, attributes = word_format(read.dtype.value)
    reduction = first_k if first_k is not None else driver.binary(body, 'mul', group, driver.const(body, terms))
    logical = (outer, reduction) if axis == 0 else (reduction, outer)
    coordinates = tuple(driver.const(body, 0) if index is None else logical[index] for index in mapping)

    def operand(value, predicate, items):
        shift = len(read.shape)-len(value.shape)
        return vector_operand(driver, value, coordinates[shift:], vector_axis-shift,
                              predicate, items)

    mask = operand(read.args[-2], pg, body)
    mask = driver.emit(body, 'arm_logical_and', 'vpred', pg, pg, mask)
    zero = driver.emit(body, 'arm_splat_i32', 'vi32', driver.const(body, 0, 'i32'))
    active = driver.emit(body, 'arm_any', 'bool', mask)
    inner = []
    index = operand(read.args[2], mask, inner)
    attrs = {'input': driver.buffer_refs[source].slot, **attributes}
    if in_bounds(read.args[2], read.args[-2], math.prod(source.shape)):
        attrs['in_bounds'] = True
    loaded, result = driver.value('vi32'), driver.value('vi32')
    inner.append(Instruction('reference_vector_read', loaded, (mask, index, zero), attrs))
    body.append(Instruction('if_value', result, (active, loaded, zero), body=inner))
    return result
