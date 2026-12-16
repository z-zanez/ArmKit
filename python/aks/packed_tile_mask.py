"""Prove affine row masks for packed reads without changing effect order."""
import math

from .lowering import Instruction


def convex_operands(analysis, mask, axis, lanes):
    pending, seen, operands = [(mask, axis)], set(), {}
    while pending:
        node, selected = pending.pop()
        if (node, selected) in seen:
            continue
        seen.add((node, selected))
        if len(seen) > 128:
            return None
        if analysis.increment(node, selected) == 0:
            continue
        if node.op in {'logical_and', 'broadcast_to'}:
            pending.extend((arg, selected-len(node.shape)+len(arg.shape)) for arg in node.args)
        elif node.op == 'after':
            pending.append((node.args[1], selected))
        elif node.op in {'lt', 'le', 'gt', 'ge', 'eq'}:
            for arg in node.args:
                projected = selected-len(node.shape)+len(arg.shape)
                step = analysis.increment(arg, projected)
                if arg.dtype.value != 'i32' or step is None or abs(step)*(lanes-1) >= 2**31:
                    return None
                if step:
                    operands[arg] = step*(lanes-1)
        else:
            return None
    return tuple(operands.items())


def total_mask(driver, root, *, readable_scalars=()):
    pending, seen = [root], set()
    pure = {'constant', 'axis_indices', 'arange', 'add', 'sub', 'mul', 'lt', 'le', 'gt', 'ge',
            'eq', 'ne', 'logical_and', 'logical_or', 'logical_xor', 'logical_not',
            'broadcast_to', 'reshape', 'transpose', 'cast', 'select'}
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if len(seen) > 128 or node.dtype.value not in {'i32', 'bool'}:
            return False
        if node in driver.region_values:
            continue
        # A caller may already have evaluated these scalar inputs at the same
        # effect position. Never extend this fact to tensor-indexed reads.
        if node in readable_scalars and node.op == 'input' and not node.shape:
            continue
        if node in driver.materialized:
            if math.prod(node.shape) != 1:
                return False
            continue
        if node.op == 'after':
            if driver.completed_capture_effect(node.args[0]):
                pending.append(node.args[1])
            else:
                pending.extend(node.args)
            continue
        if node.op == 'axis_extent' and type(node.args[0].shape[node.attr('axis')]) is int:
            continue
        if node.op not in pure:
            return False
        pending.extend(node.args)
    return True


def row_values(driver, selected, axis, extent, first, start, pg, zero, body):
    """Return row words, or None to retain the original per-row checks."""
    from .sve_reference import _increments
    from .packed_reference_words import word_format
    read, source, mapping, vector_axis = selected
    terms, attributes = word_format(read.dtype.value)
    if not total_mask(driver, read.args[-2]):
        return None
    mask_axis = vector_axis-len(read.shape)+len(read.args[-2].shape)
    varying = convex_operands(_increments(driver), read.args[-2], mask_axis, driver.lanes)
    if varying is None:
        return None
    lanes = driver.lanes
    false = driver.const(body, False, 'bool')

    def coordinates(row, target):
        current = driver.binary(target, 'add', first, driver.const(target, row))
        logical = (current, start) if axis == 0 else (start, current)
        return current, tuple(driver.const(target, 0) if i is None else logical[i] for i in mapping)

    def row_mask(current, coords, target):
        valid = driver.emit(target, 'lt', 'bool', current, driver.const(target, extent))
        mask_body = []
        mask_node = read.args[-2]
        mask = driver.expression(mask_node,
            driver.broadcast_indices(mask_body, coords, mask_node.shape), mask_body, {})
        active = driver.value('bool')
        target.append(Instruction('if_value', active, (valid, mask, false), body=mask_body))
        return active

    endpoints, masks = [], []
    for row in (0, lanes-1):
        current, coords = coordinates(row, body)
        endpoints.append(coords)
        masks.append(row_mask(current, coords, body))
    endpoints_active = driver.emit(body, 'logical_and', 'bool', *masks)
    proof = []
    unwrapped = driver.const(proof, True, 'bool')
    # Constant modular increments plus this signed endpoint difference exclude
    # wraparound. Affine comparisons true at both ends then hold throughout.
    for node, difference in varying:
        ends = [driver.cast(proof, driver.expression(node,
            driver.broadcast_indices(proof, coords, node.shape), proof, {}), 'i64') for coords in endpoints]
        actual = driver.binary(proof, 'sub', ends[1], ends[0])
        continuous = driver.emit(proof, 'eq', 'bool', actual, driver.const(proof, difference))
        unwrapped = driver.emit(proof, 'logical_and', 'bool', unwrapped, continuous)
    all_active = driver.value('bool')
    body.append(Instruction('if_value', all_active, (endpoints_active, unwrapped, false), body=proof))

    def load_row(coords, target):
        index_node = read.args[2]
        origin = driver.expression(index_node,
            driver.broadcast_indices(target, coords, index_node.shape), target, {})
        index = driver.emit(target, 'arm_index_i32', 'vi32', origin, driver.const(target, terms, 'i32'))
        origin = driver.cast(target, origin, 'i64')
        loaded = driver.value('vi32')
        target.append(Instruction('reference_vector_read', loaded, (pg, index, zero, origin),
            {'input': driver.buffer_refs[source].slot, **attributes,
             'contiguous': True, 'origin_in_bounds': True, 'in_bounds': True}))
        return loaded

    fast, slow, fast_values, slow_values = [], [], [], []
    for row in range(lanes):
        _, coords = coordinates(row, fast)
        fast_values.append(load_row(coords, fast))
        current, coords = coordinates(row, slow)
        mask = row_mask(current, coords, slow)
        active_body = []
        loaded = load_row(coords, active_body)
        result = driver.value('vi32')
        slow.append(Instruction('if_value', result, (mask, loaded, zero), body=active_body))
        slow_values.append(result)
    values = tuple(driver.value('vi32') for _ in range(lanes))
    body.append(Instruction('if_values', args=(all_active, *fast_values, *slow_values),
        attrs={'results': values, 'then_count': len(fast)}, body=fast+slow))
    return values
