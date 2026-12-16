"""Lower modulo-byte expressions fed by bit fields of wider integer words."""
import math

from .lowering import Instruction


_BINARY = {'add', 'sub', 'mul', 'bit_and', 'bit_or', 'bit_xor'}


def _literal(node):
    return node.attr('value') if node.op == 'constant' and not node.shape else None


def _field(node):
    value, mask = node, 255
    if value.op == 'bit_and':
        left, right = value.args
        if _literal(left) is not None:
            left, right = right, left
        if _literal(right) is None:
            return None
        value, mask = left, _literal(right) & 255
    shift = 0
    if value.op == 'shift_right':
        value, distance = value.args
        if _literal(distance) is None:
            return None
        shift = _literal(distance) & 31
    byte, within = divmod(shift, 8)
    if value.op != 'input' or mask >> (8-within):
        return None
    return value, byte, within, mask


def fields(output):
    if (output.op != 'cast' or output.dtype.value not in {'u8', 'i8'}
            or not output.shape or output.args[0].dtype.value != 'i32'):
        return None
    leaves, visited = {}, set()

    def visit(n):
        if n in visited:
            return True
        visited.add(n)
        if n.dtype.value != 'i32':
            return False
        if _literal(n) is not None:
            return True
        field = _field(n)
        if field is not None and field[0].shape == output.shape and field[0].dtype.value == 'i32':
            leaves[n] = field
            return True
        return n.op in _BINARY and all(visit(a) for a in n.args)

    if visit(output.args[0]) and len({(v[0], v[1]) for v in leaves.values()}) > 1:
        return leaves
    return None


def lower(d):
    if (not d.target.triple.startswith('aarch64-') or len(d.kernel.outputs) != 1
            or d.schedule.output_layout != 'contiguous' or d.schedule.vector_loop != 'masked'
            or d.region_plan or d.buffer_refs or d.materialized or d.preparations):
        return None
    out, = d.kernel.outputs
    leaves = fields(out)
    if leaves is None or out.shape[-1] < d.lanes:
        return None
    sources = tuple(dict.fromkeys(v[0] for v in leaves.values()))
    length, width = out.shape[-1], d.lanes * 4
    guard, rows, step = [], [], []
    unit = d.const(guard, 1)
    condition = None
    for source in sources:
        stride = d.view_stride(source, len(out.shape)-1, guard)
        valid = d.binary(guard, 'eq', stride, unit, 'bool')
        condition = valid if condition is None else d.binary(guard, 'and', condition, valid, 'bool')
    row, chunk = d.value('i64'), d.value('i64')
    prefix = d.unravel(out.shape[:-1], row, rows)
    column = d.binary(step, 'mul', chunk, d.const(step, width))
    mask = d.emit(step, 'arm_predicate_bytes', 'vpred8',
                  d.binary(step, 'sub', d.const(step, length), column))
    records = {}
    for source in sources:
        offset = d.view_offset(source, (*prefix, column), step)
        records[source] = d.emit(step, 'arm_word_bytes', 'v4bytes', mask, offset, input=d.inputs[source])
    cache, components = {}, {}

    def evaluate(node):
        if node in cache:
            return cache[node]
        if node in leaves:
            source, byte, shift, bits = leaves[node]
            key = source, byte
            if key not in components:
                components[key] = d.emit(step, 'arm_word_byte', 'vi8', records[source], byte=byte)
            v = components[key]
            if shift:
                v = d.emit(step, 'arm_byte_lsr', 'vi8', mask, v, shift=shift)
            if bits != 255 >> shift:
                v = d.emit(step, 'arm_byte_mask', 'vi8', mask, v, bits=bits)
        elif _literal(node) is not None:
            v = d.emit(step, 'arm_byte_splat', 'vi8', bits=_literal(node) & 255)
        else:
            a, b = (evaluate(arg) for arg in node.args)
            v = d.emit(step, 'arm_modular_byte', 'vi8', mask, a, b, operation=node.op)
        cache[node] = v
        return v

    result = evaluate(out.args[0])
    dest = d.binary(step, 'add', d.binary(step, 'mul', row, d.const(step, length)), column)
    step.append(Instruction('arm_store_packed_bytes', args=(mask, dest, result), attrs={'output': 0}))
    rows.append(Instruction('for', attrs=dict(iv=chunk, extent=(length+width-1)//width), body=step))
    packed = Instruction('for', attrs=dict(iv=row, extent=math.prod(out.shape[:-1])), body=rows)
    previous = getattr(d, 'direct_read_views', ())
    d.direct_read_views = set(sources)
    try:
        fallback = d.output(out, 0)
    finally:
        d.direct_read_views = previous
    guard.append(Instruction('if_values', args=(condition,), attrs=dict(results=(), then_count=1),
                             body=[packed, *fallback]))
    d.workspace_buffers.clear()
    return d.make_program(guard, workspace_bytes=0)
