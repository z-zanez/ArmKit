"""Carry the next packed operand group across full-K loop backedges."""

from .lowering import Instruction
from .pipeline_dependencies import operand_stage, accumulator_stage, validate_reordering


def pipeline(l, body, load, compute, vector_type, nr, nc, *, groups=None):
    groups = l.groups if groups is None else groups
    if not groups:
        return
    def checked_load(destination, group):
        start = len(destination)
        operands = load(destination, group)
        return operands, operand_stage(destination[start:])

    def checked_compute(destination, operands, upcoming=None):
        start = len(destination)
        compute(destination, operands)
        current = accumulator_stage(destination[start:])
        if l.schedule.load_ahead > 1 and current.definitions:
            raise ValueError('multistage compute must not define scalar or vector values')
        if upcoming is not None:
            validate_reordering(current, upcoming)

    if l.schedule.load_ahead > 1:
        _multistage(l, body, checked_load, checked_compute, vector_type, nr, nc, groups)
        return

    unroll = l.schedule.reduction_unroll
    chunks, tail = divmod(groups - 1, unroll)
    pending, _ = checked_load(body, l.const(body, 0))
    if chunks:
        inner, iv = [], l.value('i64')
        accs = tuple(l.value(vector_type) for _ in range(nr + nc))
        results = tuple(l.value(vector_type) for _ in accs)
        current = (accs[:nr], accs[nr:])
        base = l.binary(inner, 'mul', iv, l.const(inner, unroll))
        for step in range(unroll):
            group = l.binary(inner, 'add', base, l.const(inner, step + 1))
            upcoming, dependency = checked_load(inner, group)
            checked_compute(inner, current, dependency)
            current = upcoming
        body.append(Instruction('reduce_group', args=tuple(current[0] + current[1]),
            attrs={'iv': iv, 'extent': chunks, 'accs': accs, 'results': results,
                   'initials': tuple(pending[0] + pending[1]), 'unroll': False}, body=inner))
        pending = (results[:nr], results[nr:])
    for step in range(tail):
        upcoming, dependency = checked_load(body, l.const(body, chunks * unroll + step + 1))
        checked_compute(body, pending, dependency)
        pending = upcoming
    checked_compute(body, pending)


def _multistage(l, body, load, compute, vector_type, nr, nc, groups):
    """Rotate SSA operand groups without changing ZA accumulation order.

    All loads are read-only and all compute stages only update ZA. Pending
    operands cross backedges as SSA values, never as aliased scratch slots.
    """
    distance = min(l.schedule.load_ahead, groups)
    width = nr + nc

    def unpack(values):
        return [(values[i:i + nr], values[i + nr:i + width])
                for i in range(0, len(values), width)]

    def flatten(operands):
        return tuple(v for a, b in operands for v in (*a, *b))

    pending = [load(body, l.const(body, group))[0] for group in range(distance)]
    chunks, tail = divmod(groups - distance, l.schedule.reduction_unroll)
    if chunks:
        inner, iv = [], l.value('i64')
        accs = tuple(l.value(vector_type) for _ in range(distance * width))
        results = tuple(l.value(vector_type) for _ in accs)
        current = unpack(accs)
        base = l.binary(inner, 'mul', iv, l.const(inner, l.schedule.reduction_unroll))
        for step in range(l.schedule.reduction_unroll):
            group = l.binary(inner, 'add', base, l.const(inner, distance + step))
            upcoming, dependency = load(inner, group)
            compute(inner, current.pop(0), dependency)
            current.append(upcoming)
        body.append(Instruction('reduce_group', args=flatten(current),
            attrs={'iv': iv, 'extent': chunks, 'accs': accs, 'results': results,
                   'initials': flatten(pending), 'unroll': False}, body=inner))
        pending = unpack(results)
    for step in range(tail):
        group = chunks * l.schedule.reduction_unroll + distance + step
        upcoming, dependency = load(body, l.const(body, group))
        compute(body, pending.pop(0), dependency)
        pending.append(upcoming)
    for operands in pending:
        compute(body, operands)
