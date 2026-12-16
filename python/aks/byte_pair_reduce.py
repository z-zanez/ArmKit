"""Combine adjacent integer partials before widening interleaved byte fields."""

from .indexing import index_map


def plan(root, count, access):
    """Distribute a two-element sum over a modular sum of byte products."""
    if root.op != 'add' or root.shape != (count,) or root.dtype.value != 'i32':
        return None
    a, b = root.args
    if (a.op != 'index' or b.op != 'index' or a.args[0] is not b.args[0]
            or a.args[0].shape != (2 * count,)):
        return None
    if {tuple(index_map(n.args[0].shape, n.attr('index'))) for n in (a, b)} != {
            ((0, 0, 2),), ((0, 1, 2),)}:
        return None
    def field(n):
        if n.op != 'cast' or n.dtype.value != 'i32' or n.shape != (2 * count,):
            return None
        v = n.args[0]
        fact = access.view(v)
        if (v.dtype.value not in {'i8', 'u8'} or fact is None
                or fact.leaf.shape != (2 * count, 2) or fact.leaf.op != 'input'
                or fact.axes[0].input_axis != 0 or fact.axes[0].multiplier != 1
                or fact.origin not in ((0, 0), (0, 1))):
            return None
        return fact.leaf, fact.origin[1]

    pending, terms = [(a.args[0], 1)], []
    while pending:
        value, sign = pending.pop()
        if value.dtype.value != 'i32' or len(pending) + len(terms) >= 8:
            return None
        if value.op in ('add', 'sub'):
            pending.append((value.args[1], -sign if value.op == 'sub' else sign))
            pending.append((value.args[0], sign))
        elif value.op == 'mul':
            left, right = map(field, value.args)
            if left is None or right is None or left[0].dtype != right[0].dtype:
                return None
            terms.append((sign, left, right))
        else:
            return None
    return terms


def emit(d, body, first, pg, active, plans):
    """Zero masked bytes, align the two fields, and sum products in INT32."""
    addr = d.binary(body, 'mul', first, d.const(body, 4))
    mask = d.emit(body, 'arm_predicate_bytes', 'vpred8', d.const(body, 4 * active))
    words, fields = {}, {}
    def splat(n):
        return d.emit(body, 'arm_splat_i32', 'vi32', d.const(body, n, 'i32'))
    zero, low, high = splat(0), splat(0x00ff00ff), splat(-16711936)

    def read(item, dest, isolate):
        src, offset = item
        key = src, offset, dest, isolate
        if key in fields:
            return fields[key]
        if src not in words:
            words[src] = d.emit(body, 'arm_byte_words', 'vi32', mask, addr, input=d.inputs[src])
        val = words[src]
        if dest != offset:
            op = 'arm_integer_shift_left' if dest else 'arm_integer_shift_right'
            val = d.emit(body, op, 'vi32', pg, val, splat(8))
        if isolate:
            val = d.emit(body, 'arm_integer_bit_and', 'vi32', pg, val, high if dest else low)
        fields[key] = val
        return fields[key]

    results = []
    for terms in plans:
        acc = zero
        for sign, left, right in terms:
            # A zero byte on either side is enough. Bits shifted from
            # adjacent records on the other side cannot affect the sum.
            x = read(left, left[1], True)
            y = read(right, left[1], False)
            value = d.emit(body, 'arm_byte_dot', 'vi32', acc if sign > 0 else zero,
                           x, y, signed=left[0].dtype.value == 'i8')
            acc = value if sign > 0 else d.emit(body, 'arm_integer_sub', 'vi32', pg, acc, value)
        results.append(acc)
    return results
