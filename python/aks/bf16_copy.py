"""Signed-unit-stride BF16 materialization with a separate vector tail."""
from . import bf16_storage as compact
from .lowering import Instruction


def linear_pack(l, node, axis, base, order, panel):
    raw = node.args[0]
    span = panel or node.shape[axis]
    other = 1-axis
    if not span or not node.shape[other]: return []
    leaf, _ = l.view(raw)
    setup = []
    stride = l.view_stride(raw, axis, setup)
    forward = l.binary(setup, 'eq', stride, l.const(setup, 1), 'bool')
    reverse = l.binary(setup, 'eq', stride, l.const(setup, -1), 'bool')
    contiguous = l.binary(setup, 'logical_or', forward, reverse, 'bool')
    fallback = l.binary(setup, 'eq', contiguous, l.const(setup, False, 'bool'), 'bool')

    def traversal(backwards):
        panels, rows, vectors, tail = [], [], [], []
        pi, ri, vi, ti = (l.value('i64') for _ in range(4))
        first = l.binary(panels, 'mul', pi, l.const(panels, span))
        width = l.minimum(panels, l.const(panels, span),
            l.binary(panels, 'sub', l.const(panels, node.shape[axis]), first))
        count = l.binary(panels, 'idiv', width, l.const(panels, 8))
        copied = l.binary(panels, 'mul', count, l.const(panels, 8))
        rest = l.binary(panels, 'sub', width, copied)

        def coordinates(value): return (value, ri) if axis == 0 else (ri, value)

        begin = l.binary(vectors, 'add', first, l.binary(vectors, 'mul', vi, l.const(vectors, 8)))
        source_begin = l.binary(vectors, 'add', begin, l.const(vectors, 7)) if backwards else begin
        source = l.view_offset(raw, coordinates(source_begin), vectors)
        value = l.emit(vectors, 'pack_load8halfs', 'v8u16', source, input=l.inputs[leaf])
        if backwards:
            value = l.emit(vectors, 'shuffle8halfs', 'v8u16', value, value, mask=tuple(range(7, -1, -1)))
        destination = compact.compact_offset(l, node, coordinates(begin), vectors, base, order, panel)
        address = l.binary(vectors, 'mul', destination, l.const(vectors, 2))
        vectors.append(Instruction('pack_store8halfs', args=(address, value)))
        index = l.binary(tail, 'add', first, l.binary(tail, 'add', copied, ti))
        value = l.expression(raw, coordinates(index), tail, {})
        destination = compact.compact_offset(l, node, coordinates(index), tail, base, order, panel)
        tail.append(Instruction('pack_store', args=(destination, value)))
        rows.extend((Instruction('for', attrs=dict(iv=vi, extent=count), body=vectors),
                     Instruction('for', attrs=dict(iv=ti, extent=rest), body=tail)))
        panels.append(Instruction('for', attrs=dict(iv=ri, extent=node.shape[other]), body=rows))
        return [Instruction('for', attrs=dict(iv=pi, extent=(node.shape[axis]+span-1)//span), body=panels)]

    setup.extend((Instruction('if', args=(forward,), body=traversal(False)),
                  Instruction('if', args=(reverse,), body=traversal(True)),
                  Instruction('if', args=(fallback,), body=compact.pack_compact(l, node, axis, base, order, panel))))
    return setup


