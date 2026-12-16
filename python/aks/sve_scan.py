"""Exact modulo-2**32 horizontal prefix scans shared by both SVE backends."""

import math

from .lowering import Instruction


def integer_horizontal_scan(l, node):
    if node.dtype.value != 'i32' or node.attr('axis') != len(node.shape) - 1:
        raise ValueError('horizontal SVE prefix scan requires an INT32 last-axis result')
    if not math.prod(node.shape): return []
    length = node.shape[-1]
    body = [l.workspace_begin(node)]
    sequence, step = [], []
    line, chunk = l.value('i64'), l.value('i64')
    coordinates = l.unravel(node.shape[:-1], line, sequence)
    full = l.emit(sequence, 'arm_full_predicate', 'vpred')
    shifts = []
    distance = 1
    while distance < l.lanes:
        shifts.append(l.emit(sequence, 'arm_index_i32', 'vi32',
                             l.const(sequence, -distance, 'i32'), l.const(sequence, 1, 'i32')))
        distance *= 2
    traversed = l.binary(step, 'mul', chunk, l.const(step, l.lanes))
    remaining = l.binary(step, 'sub', l.const(step, length), traversed)
    active = l.minimum(step, remaining, l.const(step, l.lanes))
    col = l.binary(step, 'sub', remaining, active) if node.attr('reverse') else traversed
    pg = l.emit(step, 'arm_predicate', 'vpred', active)
    indices = coordinates + (col,)
    value = l.vector_expression(node.args[0], indices, len(node.shape) - 1, pg, step, {})
    reverse_indices = None
    if node.attr('reverse'):
        last = l.cast(step, l.binary(step, 'sub', active, l.const(step, 1)), 'i32')
        reverse_indices = l.emit(step, 'arm_index_i32', 'vi32', last, l.const(step, -1, 'i32'))
        value = l.emit(step, 'arm_table_i32', 'vi32', value, reverse_indices)
    # TBL returns zero for out-of-range (including negative) lane indices.
    # Each stage doubles the covered prefix; integer wraparound is associative.
    for shift in shifts:
        moved = l.emit(step, 'arm_table_i32', 'vi32', value, shift)
        value = l.emit(step, 'arm_integer_add', 'vi32', full, value, moved)
    carry, result = l.value('i32'), l.value('i32')
    broadcast = l.emit(step, 'arm_splat_i32', 'vi32', carry)
    inclusive = l.emit(step, 'arm_integer_add', 'vi32', pg, value, broadcast)
    update = l.emit(step, 'arm_extract', 'i32', pg, inclusive)
    if node.attr('exclusive'):
        prior = l.emit(step, 'arm_table_i32', 'vi32', value, shifts[0])
        value = l.emit(step, 'arm_integer_add', 'vi32', pg, prior, broadcast)
    else:
        value = inclusive
    if reverse_indices is not None:
        value = l.emit(step, 'arm_table_i32', 'vi32', value, reverse_indices)
    offset = l.linear_offset(node.shape, indices, step, l.materialized[node][0] // 4)
    step.append(Instruction('arm_workspace_store_i32', args=(pg, offset, value)))
    sequence.append(Instruction('reduce', result, (update,),
        {'iv': chunk, 'acc': carry, 'extent': (length + l.lanes - 1) // l.lanes,
         'initial': 0, 'scan_engine': 'sve-integer-prefix'}, step))
    body.append(Instruction('for', attrs={'iv': line, 'extent': math.prod(node.shape[:-1])}, body=sequence))
    return body
