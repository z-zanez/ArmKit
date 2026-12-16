"""Compiler-owned exact BF16 storage for guarded matrix operands."""
import math

from .lowering import Instruction
from .partition import _input_view


def compact(l, node):
    dot = getattr(l, 'dot', None)
    return (l.schedule._compact_bf16_rhs and dot is not None
            and node is dot.args[1] and node is not dot.args[0]
            and l.schedule.matrix_engine == 'sme' and l.schedule.math_mode == 'strict'
            and l.schedule.bf16_mode == 'strict' and node in l.computed_operands
            and node.op == 'cast' and node.dtype.value == 'f32'
            and node.args[0].dtype.value == 'bf16' and _input_view(node.args[0]) and len(node.shape) == 2)


def compact_offset(l, node, indices, body, base, order, panel, *, relative=False):
    offset = l.const(body, 0)
    if panel:
        offset = l.binary(body, 'idiv', indices[order[-1]], l.const(body, panel))
    for axis in order:
        extent = panel if panel and axis == order[-1] else node.shape[axis]
        offset = l.binary(body, 'mul', offset, l.const(body, extent))
        index = l.const(body, 0) if node.shape[axis] == 1 else indices[axis]
        if panel and axis == order[-1]:
            index = l.binary(body, 'rem', index, l.const(body, panel))
        offset = l.binary(body, 'add', offset, index)
    if relative:
        return offset
    return l.binary(body, 'add', offset, l.workspace_base(body, base * 4, unit=2))


def transpose8(l, body, vectors):
    def zip_pair(a, b, chunk):
        results = []
        for half in (0, 4):
            mask = tuple(i for start in range(half, half + 4, chunk)
                         for first in (start, start + 8) for i in range(first, first + chunk))
            results.append(l.emit(body, 'shuffle8halfs', 'v8u16', a, b, mask=mask))
        return results
    first = [zip_pair(vectors[i], vectors[i + 1], 1) for i in range(0, 8, 2)]
    second = []
    for pair in (0, 2):
        second.append([*zip_pair(first[pair][0], first[pair + 1][0], 2),
                       *zip_pair(first[pair][1], first[pair + 1][1], 2)])
    return [value for index in range(4) for value in zip_pair(second[0][index], second[1][index], 4)]


def pack_compact(l, node, axis, base, order, panel):
    raw = node.args[0]
    span = panel or node.shape[axis]
    other = 1 - axis
    if not span or not node.shape[other]:
        return []
    leaf, _ = l.view(raw)
    setup = []
    direct = l.direct_view(raw, axis, setup)
    transposed = l.direct_view(raw, other, setup)
    transposed = l.binary(setup, 'and', transposed,
        l.binary(setup, 'eq', direct, l.const(setup, False, 'bool'), 'bool'), 'bool')
    neither = l.binary(setup, 'and',
        l.binary(setup, 'eq', direct, l.const(setup, False, 'bool'), 'bool'),
        l.binary(setup, 'eq', transposed, l.const(setup, False, 'bool'), 'bool'), 'bool')
    panels, outer, reduction = [], [], []
    pi, oi, ki = (l.value('i64') for _ in range(3))
    first = l.binary(panels, 'mul', pi, l.const(panels, span))
    step = l.binary(outer, 'mul', oi, l.const(outer, 8))
    begin = l.binary(outer, 'add', first, step)
    width = l.minimum(outer, l.const(outer, 8),
        l.minimum(outer, l.binary(outer, 'sub', l.const(outer, span), step),
                  l.binary(outer, 'sub', l.const(outer, node.shape[axis]), begin)))
    k0 = l.binary(reduction, 'mul', ki, l.const(reduction, 8))
    height = l.minimum(reduction, l.const(reduction, 8),
        l.binary(reduction, 'sub', l.const(reduction, node.shape[other]), k0))
    full = l.binary(reduction, 'and',
        l.binary(reduction, 'eq', width, l.const(reduction, 8), 'bool'),
        l.binary(reduction, 'eq', height, l.const(reduction, 8), 'bool'), 'bool')

    def coordinates(o, k):
        return (o, k) if axis == 0 else (k, o)

    def store(body, value, o, k):
        offset = compact_offset(l, node, coordinates(o, k), body, base, order, panel)
        address = l.binary(body, 'mul', offset, l.const(body, 2))
        body.append(Instruction('pack_store8halfs', args=(address, value)))

    straight, exchanged, scalar = [], [], []
    for index in range(8):
        k = l.binary(straight, 'add', k0, l.const(straight, index))
        source = l.view_offset(raw, coordinates(begin, k), straight)
        value = l.emit(straight, 'pack_load8halfs', 'v8u16', source, input=l.inputs[leaf])
        store(straight, value, begin, k)
    vectors = []
    for index in range(8):
        o = l.binary(exchanged, 'add', begin, l.const(exchanged, index))
        source = l.view_offset(raw, coordinates(o, k0), exchanged)
        vectors.append(l.emit(exchanged, 'pack_load8halfs', 'v8u16', source, input=l.inputs[leaf]))
    for index, value in enumerate(transpose8(l, exchanged, vectors)):
        store(exchanged, value, begin, l.binary(exchanged, 'add', k0, l.const(exchanged, index)))
    row, column = l.value('i64'), l.value('i64')
    element = []
    o = l.binary(element, 'add', begin, row)
    k = l.binary(element, 'add', k0, column)
    value = l.expression(raw, coordinates(o, k), element, {})
    offset = compact_offset(l, node, coordinates(o, k), element, base, order, panel)
    element.append(Instruction('pack_store', args=(offset, value)))
    scalar.append(Instruction('for', attrs={'iv': column, 'extent': height}, body=[
        Instruction('for', attrs={'iv': row, 'extent': width}, body=element)]))
    complete = [Instruction('if', args=(direct,), body=straight),
                Instruction('if', args=(transposed,), body=exchanged),
                Instruction('if', args=(neither,), body=scalar)]
    reduction.append(Instruction('if', args=(full,), body=complete))
    partial = l.binary(reduction, 'eq', full, l.const(reduction, False, 'bool'), 'bool')
    # Build a distinct tail body so the two branches do not share SSA results.
    tail, tr, tc = [], l.value('i64'), l.value('i64')
    o = l.binary(tail, 'add', begin, tr)
    k = l.binary(tail, 'add', k0, tc)
    value = l.expression(raw, coordinates(o, k), tail, {})
    offset = compact_offset(l, node, coordinates(o, k), tail, base, order, panel)
    tail.append(Instruction('pack_store', args=(offset, value)))
    reduction.append(Instruction('if', args=(partial,), body=[
        Instruction('for', attrs={'iv': tc, 'extent': height}, body=[
            Instruction('for', attrs={'iv': tr, 'extent': width}, body=tail)])]))
    outer.append(Instruction('for', attrs={'iv': ki, 'extent': (node.shape[other] + 7) // 8}, body=reduction))
    panels.append(Instruction('for', attrs={'iv': oi, 'extent': (span + 7) // 8}, body=outer))
    setup.append(Instruction('for', attrs={'iv': pi, 'extent': (node.shape[axis] + span - 1) // span}, body=panels))
    return setup


def register(l, node, axis):
    key = (node, axis)
    if key not in l.packed_views:
        order = tuple(i for i in range(2) if i != axis) + (axis,)
        panel = l.lanes if axis == 0 else l.schedule.tile[1] if l.rhs_panel(node, axis) else 0
        size = math.prod(node.shape) if not panel else (
            (node.shape[axis] + panel - 1) // panel * panel * node.shape[1 - axis])
        base = l.reserve_workspace(size * 2, pinned=True)
        l.packed_views[key] = (base // 4, order, panel)
    return l.packed_views[key]


def load(l, node, indices, axis, predicate, body):
    if axis not in (0, 1):
        raise ValueError('compact operand needs a matrix vector axis')
    base, order, panel = register(l, node, axis)
    offset = compact_offset(l, node, indices, body, base, order, panel, relative=True)
    lanes = l.emit(body, 'arm_index_i32', 'vi32', l.const(body, 0, 'i32'), l.const(body, 1, 'i32'))
    zero = l.emit(body, 'arm_splat', 'vf32', l.const(body, 0, 'f32'))
    return l.emit(body, 'arm_gather', 'vf32', predicate, lanes, zero, l.const(body, 1), offset,
                  storage='bf16', workspace=base * 4, _workspace_base=base * 4,
                  affine_view=True, unit_stride=True, index_extent=l.lanes)
