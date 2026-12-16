"""Fold adjacent byte fields into predicated widening loads for row reductions."""
from math import prod

from .lowering import Instruction
from .sve_reference import _increments, _reference_path


def _value(t):
    while t.op == 'after':
        t = t.args[1]
    return t


def _literal(t, n):
    t = _value(t)
    return t.op == 'constant' and not t.shape and t.attr('value') == n


def _split(t, op, literal):
    t = _value(t)
    if t.op == op and _literal(t.args[1], literal):
        return _value(t.args[0])


def _pair(d, expr):
    if expr.op != 'add' or expr.dtype.value != 'i32' or not expr.shape:
        return None
    lo, hi = map(_value, expr.args)
    high = _split(hi, 'mul', 256)
    if high is None:
        return None
    signed = _split(high, 'sub', 128)
    if signed is not None:
        high = _split(signed, 'bit_xor', 128)
    if any(v is None or v.op != 'cast' or v.dtype.value != 'i32' for v in (lo, high)):
        return None
    a, b = (_value(v.args[0]) for v in (lo, high))
    if any(n.op != 'memory_read' or n.dtype.value != 'u8' or n.shape != expr.shape
           or len(n.args) != 5 or not _literal(n.args[-1], 0) for n in (a,b)):
        return None
    path = _reference_path(d, a.args[1])
    if (a.args[1] is not b.args[1] or path is None or path[1] or prod(path[0].shape) < 2
            or b.args[0].op != 'memory_token' or b.args[0].args[0] is not a):
        return None
    base, other = _value(a.args[2]), _split(b.args[2], 'add', 1)
    if other is None or base.shape != expr.shape:
        return None
    # A single origin and a two-byte lane increment must describe both reads.
    if base is not other:
        first = _split(base, 'mul', 2)
        if first is None or _split(other, 'mul', 2) is not first:
            return None
    if _increments(d).increment(base, len(expr.shape)-1) != 2:
        return None
    mask, second = _value(a.args[-2]), _value(b.args[-2])
    if mask is not second:
        if mask.op != second.op or mask.op not in ('lt','le','ge','gt','eq'):
            return None
        if (_value(mask.args[0]) is not _value(second.args[0])
                or mask.args[1].op != 'constant'
                or not _literal(second.args[1], mask.args[1].attr('value'))):
            return None
    return a, b, path[0], 'signed' if signed is not None else 'unsigned'


def lower(d, nodes, outputs, excluded):
    if (not d.region_vectorize or not d.target.triple.startswith('aarch64-')
            or d.schedule.matrix_engine != 'sve' or not d.buffer_refs
            or not any(n.op == 'memory_read' and n.dtype.value == 'u8' for n in nodes)):
        return None
    reductions = [n for n in nodes if n.op in ('sum', 'min', 'max')]
    if len(reductions) != 1 or excluded:
        return None
    root, = reductions
    shape = root.args[0].shape
    if (root.dtype.value != 'i32' or not shape or root.attr('axis') != len(shape)-1
            or shape[-1] < d.lanes or not prod(shape)):
        return None
    # This region must contain only total integer arithmetic and read effects.
    # No write, other control flow, or unbound index array can change a read.
    allowed = {'constant','arange','buffer_input','memory_anchor','memory_token','after',
               'memory_read','reshape','broadcast_to','add','sub','mul','cast','lt','le',
               'gt','ge','eq','ne','logical_and','logical_or','bit_xor','bit_and','bit_or',
               'shift_left','shift_right'}
    pending, fields, reads = set(), {}, []
    for n in nodes:
        if n is root or n in d.materialized or n in d.region_values:
            continue
        if n.op not in allowed or n.dtype.value not in ('bool','i32','u8'):
            return None
        if n.op == 'memory_read':
            if any(a in pending for a in n.args[2:]):
                return None
            reads.append(n)
            pending.add(n)
        elif n.op != 'memory_token' and any(a in pending for a in n.args):
            pending.add(n)
            # Only insert leading singleton axes. Then a broadcasted row
            # projects to the same record both here and in the vector loop.
            if (n.op == 'reshape' and
                    (not n.args[0].shape or n.shape[-len(n.args[0].shape):] != n.args[0].shape)):
                return None
            pair = _pair(d, n)
            if pair is not None:
                fields[n] = pair
    if (not fields or pending.intersection(outputs) or
            [v for pair in fields.values() for v in pair[:2]] != reads):
        return None
    # Every read must be consumed via its reconstructed value. Singleton
    # views and broadcasts may repeat rows but must preserve the lane axis.
    covered = set()
    for n in nodes:
        if n in fields:
            if n.shape[-1] != shape[-1]:
                return None
            covered.add(n)
        elif n in pending and n.op != 'memory_read' and all(
                a not in pending or a in covered for a in n.args):
            covered.add(n)
    # Reject even token-only reads if their values would disappear.
    reachable, todo = set(), [root.args[0]]
    while todo:
        t = todo.pop()
        if t in reachable or t.op == 'memory_token':
            continue
        reachable.add(t)
        if t not in fields:
            todo.extend(t.args)
    if root.args[0] not in covered or not fields.keys() <= reachable:
        return None
    from .predicate_bounds import invalidate
    invalidate(d)
    body = []
    zero = d.const(body, 0, 'i32')
    for n in nodes:
        if n.op == 'memory_token' and n.args[0] in reads:
            d.region_values[n] = zero
    d.reserve_materialized(root)
    d.reductions[root] = d.materialized[root][0] // 4
    body.append(d.workspace_begin(root))
    d._record_fields = fields
    try:
        if all(_span(d, f, shape) is not None for f in fields.values()):
            return body + _rows(d, root, shape, fields)
        body += d.integer_horizontal(root)
    finally:
        del d._record_fields
    return body


def _span(d, field, shape):
    a, _, source, _ = field
    first = _split(a.args[2], 'mul', 2)
    limit = prod(source.shape)//2
    mask = _value(a.args[-2])
    if (first is None or first.shape != a.shape or mask.op != 'lt'
            or _value(mask.args[0]) is not first or not _literal(mask.args[1], limit)
            or _increments(d).increment(first, len(first.shape)-1) != 1
            or first.shape[-1] != shape[-1] or shape[-1] > limit):
        return None
    return first, limit


def _rows(d, root, shape, fields):
    from .sve_integer_reduce import horizontal_values
    outer, fast, slow = [], [], []
    row = d.value('i64')
    prefix = d.unravel(shape[:-1], row, outer)
    zero = d.const(outer, 0)
    origins = {}
    valid = None
    for node, field in fields.items():
        index, limit = _span(d, field, shape)
        coords = d.broadcast_indices(outer, (*prefix,zero), index.shape)
        first = d.cast(outer, d.expression(index, coords, outer, {}), 'i64')
        origins[field] = first
        for check in (d.emit(outer,'ge','bool',first,zero),
                      d.emit(outer,'le','bool',first,d.const(outer,limit-shape[-1]))):
            valid = check if valid is None else d.emit(outer,'logical_and','bool',valid,check)
    # On the interior all lanes are readable. The checked lowering handles
    # masked boundaries, negative starts and overflow without speculation.
    d._record_origins = origins
    try:
        direct, = horizontal_values(d,(root,),prefix,fast)
    finally:
        del d._record_origins
    checked, = horizontal_values(d,(root,),prefix,slow)
    value = d.value('i32')
    outer.append(Instruction('if_values', args=(valid,direct,checked),
                             attrs=dict(results=(value,),then_count=len(fast)),body=fast+slow))
    d.materialized_store(root, (*prefix,zero) if root.attr('keepdims') else prefix, value, outer)
    return [Instruction('for', attrs={'iv':row,'extent':prod(shape[:-1])},body=outer)]


def read(d, field, coords, axis, pg, body):
    a, _, source, mode = field
    if hasattr(d, '_record_origins'):
        first = d.binary(body,'add',d._record_origins[field],coords[-1])
        address = d.binary(body,'mul',first,d.const(body,2))
        zero = d.emit(body,'arm_splat_i32','vi32',d.const(body,0,'i32'))
        return d.emit(body,'reference_vector_read','vi32',pg,zero,zero,address,
                      input=d.buffer_refs[source].slot, storage='u8', contiguous=True,
                      byte_halfword=mode, in_bounds=True, origin_in_bounds=True)
    index, mask = a.args[2:4]
    offset = d.vector_expression(index, coords, axis, pg, body, {})
    active = d.vector_expression(mask, d.broadcast_indices(body, coords, mask.shape),
                                 len(mask.shape)-1, pg, body, {})
    active = d.emit(body, 'arm_logical_and', 'vpred', pg, pg, active)
    zero = d.emit(body, 'arm_splat_i32', 'vi32', d.const(body, 0, 'i32'))
    yes = []
    start = d.cast(yes, d.expression(index, coords, yes, {}), 'i64')
    value = d.emit(yes, 'reference_vector_read', 'vi32', active, offset, zero, start,
                   input=d.buffer_refs[source].slot, storage='u8', contiguous=True, byte_halfword=mode)
    result = d.value('vi32')
    body.append(Instruction('if_value', result, (d.emit(body, 'arm_any', 'bool', active), value, zero),
                            body=yes))
    return result
