"""Bounded multi-stream SVE groups with preserved short-stride traversal."""
from dataclasses import replace

from .lowering import iter_values as _values
from .register_pressure import acyclic_simd_liveness


def eligible(kernel):
    if len(kernel.outputs) != 1:
        return False
    shape = kernel.outputs[0].shape
    return (1 <= len(shape) <= 2 and all(type(n) is int and n > 0 for n in shape)
            and all(n.dtype.value == 'f32' and n.op in
                    {'input', 'constant', 'add', 'sub', 'mul', 'abs', 'fma'}
                    for n in kernel.nodes))


def group_width(kernel, schedule, lanes):
    if (schedule is None or schedule.matrix_engine != 'sve'
            or not lanes or not eligible(kernel)):
        return 0
    if schedule.math_mode != 'strict':
        from .pointwise_fma import operands
        if operands(kernel) is None:
            return 0
    streams = sum(bool(node.shape) and node.shape[-1] > 1 for node in kernel.inputs)
    if streams < 2:
        return 0
    width = next((n for n in (8, 4, 2) if n * (streams + 1) <= 24), 0)
    if not width or kernel.outputs[0].shape[-1] < 2 * width * lanes:
        return 0
    if (schedule.threads > 1 and schedule.task_axis == len(kernel.outputs[0].shape) - 1
            and schedule.task_rows and schedule.task_rows < 2 * width * lanes):
        return 0
    return width


def select_schedule(kernel, schedule, target):
    width = group_width(kernel, schedule, (target.sve_bits or 0) // 32)
    return (replace(schedule, tile=(1, width * (target.sve_bits // 32), 1), vector_loop='split-full')
            if width else schedule)


def uses_groups(kernel, schedule, lanes):
    width = group_width(kernel, schedule, lanes)
    return (bool(width) and schedule.vector_loop == 'split-full'
            and schedule.tile == (1, width * lanes, 1))


def factor_view_base(lowerer, node, indices, axis, predicate, body, value, direct_access):
    """Select the guarded source/workspace origin before the common coordinate."""
    if (not (getattr(lowerer, '_factor_stream_origin', False)
             or uses_groups(lowerer.kernel, lowerer.schedule, lowerer.lanes))
            or node.dtype.value != 'f32' or axis < 0 or node.shape[axis] <= 1
            or direct_access is not None or (node, axis) not in lowerer.packed_views or not body):
        return value
    ins = body[-1]
    if (ins.result != value or ins.op != 'arm_packed_load'
            or ins.attrs.get('splat') or len(ins.args) != 4):
        return value
    base, order, panel = lowerer.packed_views[node, axis]
    if panel or not order or order[-1] != axis:
        return value
    body.pop()
    origin = list(indices)
    origin[axis] = lowerer.const(body, 0)
    packed = lowerer.packed_offset(node, origin, body, base, order, panel)
    source = lowerer.view_offset(node, origin, body)
    body.append(replace(ins, args=(predicate, packed, source, ins.args[3], indices[axis])))
    return value


def group_blocks(blocks, register_limit=24):
    """Reorder independent lanes under the checked pointwise alias contract."""
    body = [ins for block in blocks for ins in block]
    loads = {'load', 'arm_packed_load', 'arm_gather'}
    allowed = loads | {'constant', 'stride', 'add', 'sub', 'mul', 'idiv', 'rem',
        'lt', 'le', 'gt', 'ge', 'eq', 'ne', 'and', 'or', 'select', 'logical_not',
        'arm_predicate', 'arm_full_predicate', 'arm_splat', 'arm_add', 'arm_sub',
        'arm_mul', 'arm_neg', 'arm_abs', 'arm_relu', 'arm_fma', 'arm_store'}
    if len(blocks) < 2 or any(i.body or i.op not in allowed for i in body):
        return None
    definitions = {i.result: i for i in body if i.result is not None}
    if len(definitions) != sum(i.result is not None for i in body):
        return None
    needed = {i.result for i in body if i.op in loads}
    pending = list(needed)
    while pending:
        ins = definitions.get(pending.pop())
        if ins is None:
            continue
        for value in _values((ins.args, ins.attrs)):
            if value in definitions and value not in needed:
                needed.add(value)
                pending.append(value)
    ordered = [i for i in body if i.result in needed]
    ordered += [i for i in body if i.result not in needed and i.op != 'arm_store']
    ordered += [i for i in body if i.op == 'arm_store']
    pressure = acyclic_simd_liveness(ordered)
    if pressure is None or pressure['simd_values'] > register_limit:
        return None
    return ordered


def group_body(body, register_limit=24):
    result, index = [], 0
    while index < len(body):
        first = body[index]
        end = index + 1
        if first.op == 'if':
            while end < len(body) and body[end].op == 'if' and body[end].args == first.args:
                end += 1
        changed = None
        for width in (8, 4, 2):
            if end - index >= width:
                changed = group_blocks([i.body for i in body[index:index + width]], register_limit)
                if changed is not None:
                    result.append(replace(first, body=changed))
                    index += width
                    break
        if changed is None:
            result.append(replace(first, body=group_body(first.body, register_limit)) if first.body else first)
            index += 1
    return result
