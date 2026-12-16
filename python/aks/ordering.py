"""Stable value/index bitonic networks shared by scalar and SVE lowering."""

import math

from .ir import input_tensor
from .lowering import Instruction


def validate_selection(kernel, schedule):
    selected = [n for n in kernel.semantic_nodes if n.op in {'order_values', 'order_indices'} and n.attr('k') is not None]
    if not selected: raise ValueError('selection_block requires a topk expression')
    if any(n.attr('k') > schedule.selection_block for n in selected):
        raise ValueError('selection_block must be at least every topk k in the expression')


class Comparator:
    def __init__(self, lowerer, body, predicate=None):
        self.lowerer, self.body, self.pg = lowerer, body, predicate

    def logical(self, op, a, b=None):
        operands = (a,) if b is None else (a, b)
        if self.pg is None:
            return self.lowerer.emit(self.body, 'logical_' + op, 'bool', *operands)
        return self.lowerer.emit(self.body, 'arm_logical_' + op, 'vpred', self.pg, *operands)

    def compare(self, op, a, b):
        if self.pg is None: return self.lowerer.emit(self.body, op, 'bool', a, b)
        prefix = 'arm_integer_' if a.dtype == 'vi32' else 'arm_'
        return self.lowerer.emit(self.body, prefix + op, 'vpred', self.pg, a, b)

    def select(self, predicate, yes, no):
        if self.pg is None: return self.lowerer.emit(self.body, 'select', yes.dtype, predicate, yes, no)
        op = 'arm_integer_select' if yes.dtype == 'vi32' else 'arm_select'
        return self.lowerer.emit(self.body, op, yes.dtype, self.pg, predicate, yes, no)

    def before(self, left, li, right, ri, length, *, floating, descending):
        valid = self.compare('lt', li, length)
        other_invalid = self.logical('not', self.compare('lt', ri, length))
        better = self.compare('gt' if descending else 'lt', left, right)
        equal = self.compare('eq', left, right)
        if floating:
            left_nan = self.logical('not', self.compare('eq', left, left))
            right_nan = self.logical('not', self.compare('eq', right, right))
            better = self.logical('or', better, self.logical('and', left_nan, self.logical('not', right_nan)))
            equal = self.logical('or', equal, self.logical('and', left_nan, right_nan))
        tied_first = self.logical('and', equal, self.compare('lt', li, ri))
        return self.logical('and', valid, self.logical('or', other_invalid, self.logical('or', better, tied_first)))


def lower_order(lowerer, node):
    source, attrs = node.args[0], dict(node.attrs)
    key = (source, node.attrs)
    output_index = node.op == 'order_indices'
    if key in lowerer.order_states:
        lowerer.materialized[node] = lowerer.materialized[lowerer.order_states[key][output_index]]
        return []
    results = source._order(attrs['k'], attrs['axis'], attrs['descending'])
    for result in results: lowerer.reserve_materialized(result)
    lowerer.order_states[key] = results
    lowerer.materialized[node] = lowerer.materialized[results[output_index]]
    if not math.prod(node.shape): return []
    axis = attrs['axis']
    length, kept = source.shape[axis], node.shape[axis]
    block = lowerer.schedule.selection_block if attrs['k'] is not None else 0
    padded = 2 * block if block else 1 << (length - 1).bit_length()
    storage = source.dtype.accumulator.value
    vector = lowerer.region_vectorize
    width = lowerer.lanes if vector else 1
    slots = []
    for _ in range(2):
        pair = tuple(input_tensor('order_' + lowerer.value('i64').name, (padded,), dtype)
                     for dtype in (storage, 'i32'))
        for slot in pair: lowerer.reserve_materialized(slot)
        slots.append(pair)
    body = [lowerer.workspace_begin(result) for result in results]
    row, row_body = lowerer.value('i64'), []
    outer_shape = source.shape[:axis] + source.shape[axis + 1:]
    coordinates = lowerer.unravel(outer_shape, row, row_body)

    def at_axis(position):
        return coordinates[:axis] + (position,) + coordinates[axis:]

    def const(items, value, dtype='i64'):
        return lowerer.const(items, value, dtype)

    def vector_constant(items, value, dtype='i32'):
        return lowerer.emit(items, 'arm_splat' if dtype == 'f32' else 'arm_splat_i32',
                            'vf32' if dtype == 'f32' else 'vi32', const(items, value, dtype))

    def store(slot, position, value, items, pg=None):
        if pg is None:
            lowerer.materialized_store(slot, (position,), value, items)
        else:
            offset = lowerer.emit(items, 'add', 'i64', position,
                                   lowerer.workspace_base(items, lowerer.materialized[slot][0], unit=4))
            op = 'arm_workspace_store' if slot.dtype.floating else 'arm_workspace_store_i32'
            items.append(Instruction(op, args=(pg, offset, value)))

    def load(slot, position, items, pg=None, *, gathered=False):
        if pg is None: return lowerer.materialized_load(slot, (position,), items)
        base = lowerer.materialized[slot][0]
        dtype = 'vf32' if slot.dtype.floating else 'vi32'
        if gathered:
            return lowerer.emit(items, 'arm_gather', dtype, pg, position,
                vector_constant(items, 0, slot.dtype.value), const(items, 1),
                workspace=base, storage=slot.dtype.value, _workspace_base=base)
        offset = lowerer.emit(items, 'add', 'i64', position, lowerer.workspace_base(items, base, unit=4))
        return lowerer.emit(items, 'arm_workspace_load' if slot.dtype.floating else 'arm_workspace_load_i32',
                            dtype, pg, offset, splat=False)

    network_body = row_body
    if block:
        carry = tuple(input_tensor('carry_' + lowerer.value('i64').name, (block,), dtype)
                      for dtype in (storage, 'i32'))
        for slot in carry: lowerer.reserve_materialized(slot)
        row_body += [lowerer.workspace_begin(slot) for slot in carry]
        initial, iv = [], lowerer.value('i64')
        position = lowerer.emit(initial, 'mul', 'i64', iv, const(initial, width))
        pg = (lowerer.emit(initial, 'arm_predicate', 'vpred',
                          lowerer.emit(initial, 'sub', 'i64', const(initial, block), position)) if vector else None)
        for slot, number in zip(carry, (0, 2147483647)):
            value = vector_constant(initial, number, slot.dtype.value) if vector else const(initial, number, slot.dtype.value)
            store(slot, position, value, initial, pg)
        row_body.append(Instruction('for', attrs={'iv': iv, 'extent': (block + width - 1) // width}, body=initial))
        network_body, batch = [], lowerer.value('i64')
        origin = lowerer.emit(network_body, 'mul', 'i64', batch, const(network_body, block))
        transfer, iv = [], lowerer.value('i64')
        position = lowerer.emit(transfer, 'mul', 'i64', iv, const(transfer, width))
        pg = (lowerer.emit(transfer, 'arm_predicate', 'vpred',
                          lowerer.emit(transfer, 'sub', 'i64', const(transfer, block), position)) if vector else None)
        for source_slot, destination in zip(carry, slots[0]):
            store(destination, position, load(source_slot, position, transfer, pg), transfer, pg)
        network_body += [lowerer.workspace_begin(slot) for slot in slots[0]]
        network_body.append(Instruction('for', attrs={'iv': iv, 'extent': (block + width - 1) // width}, body=transfer))

    initialize, chunk = [], lowerer.value('i64')
    position = lowerer.emit(initialize, 'mul', 'i64', chunk, const(initialize, width))
    logical_position = lowerer.emit(initialize, 'add', 'i64', origin, position) if block else position
    initialized_extent = block or padded
    if vector:
        pg = lowerer.emit(initialize, 'arm_predicate', 'vpred',
                          lowerer.emit(initialize, 'sub', 'i64', const(initialize, initialized_extent), position))
        present = lowerer.emit(initialize, 'arm_predicate', 'vpred',
                               lowerer.emit(initialize, 'sub', 'i64', const(initialize, length), logical_position))
        if block: present = lowerer.emit(initialize, 'arm_logical_and', 'vpred', pg, pg, present)
        safe = lowerer.minimum(initialize, logical_position, const(initialize, length - 1))
        value = lowerer.vector_expression(source, at_axis(safe), axis, present, initialize, {})
        compare = Comparator(lowerer, initialize, pg)
        value = compare.select(present, value, vector_constant(initialize, 0, storage))
        index = lowerer.emit(initialize, 'arm_index_i32', 'vi32', lowerer.cast(initialize, logical_position, 'i32'), const(initialize, 1, 'i32'))
        index = compare.select(present, index, vector_constant(initialize, 2147483647))
    else:
        pg = None
        present = lowerer.emit(initialize, 'lt', 'bool', logical_position, const(initialize, length))
        nested = []
        term = lowerer.cast(nested, lowerer.expression(source, at_axis(logical_position), nested, {}), storage)
        value = lowerer.value(storage)
        zero = const(initialize, 0, storage)
        initialize.append(Instruction('if_value', value, (present, term, zero), body=nested))
        index = lowerer.emit(initialize, 'select', 'i32', present,
                              lowerer.cast(initialize, logical_position, 'i32'), const(initialize, 2147483647, 'i32'))
    destination = lowerer.emit(initialize, 'add', 'i64', const(initialize, block), position) if block else position
    for slot, value in zip(slots[0], (value, index)): store(slot, destination, value, initialize, pg)
    if not block: network_body += [lowerer.workspace_begin(slot) for slot in slots[0]]
    network_body.append(Instruction('for', attrs={'iv': chunk, 'extent': (initialized_extent + width - 1) // width}, body=initialize))
    current, following = slots
    stage = 2
    while stage <= padded:
        distance = stage // 2
        while distance:
            inner, chunk = [], lowerer.value('i64')
            position = lowerer.emit(inner, 'mul', 'i64', chunk, const(inner, width))
            if vector:
                pg = lowerer.emit(inner, 'arm_predicate', 'vpred',
                                  lowerer.emit(inner, 'sub', 'i64', const(inner, padded), position))
                positions = lowerer.emit(inner, 'arm_index_i32', 'vi32',
                                          lowerer.cast(inner, position, 'i32'), const(inner, 1, 'i32'))
                compare = Comparator(lowerer, inner, pg)
                delta, zero = vector_constant(inner, distance), vector_constant(inner, 0)
                bit = lowerer.emit(inner, 'arm_integer_and', 'vi32', pg, positions, delta)
                low = compare.compare('eq', bit, zero)
                if stage == padded:
                    forward = pg
                else:
                    bit = lowerer.emit(inner, 'arm_integer_and', 'vi32', pg, positions, vector_constant(inner, stage))
                    forward = compare.compare('eq', bit, zero)
                partner = compare.select(low,
                    lowerer.emit(inner, 'arm_integer_add', 'vi32', pg, positions, delta),
                    lowerer.emit(inner, 'arm_integer_sub', 'vi32', pg, positions, delta))
                limit = vector_constant(inner, length)
            else:
                pg = None
                compare = Comparator(lowerer, inner)
                def bit_clear(divisor):
                    quotient = lowerer.emit(inner, 'idiv', 'i64', position, const(inner, divisor))
                    bit = lowerer.emit(inner, 'rem', 'i64', quotient, const(inner, 2))
                    return compare.compare('eq', bit, const(inner, 0))
                low, forward = bit_clear(distance), bit_clear(stage)
                partner = compare.select(low,
                    lowerer.emit(inner, 'add', 'i64', position, const(inner, distance)),
                    lowerer.emit(inner, 'sub', 'i64', position, const(inner, distance)))
                limit = const(inner, length, 'i32')
            left, li = (load(slot, position, inner, pg) for slot in current)
            right, ri = (load(slot, partner, inner, pg, gathered=vector) for slot in current)
            first = compare.before(left, li, right, ri, limit,
                                   floating=source.dtype.floating, descending=attrs['descending'])
            want_first = compare.logical('not', compare.logical('xor', low, forward))
            choose = compare.logical('not', compare.logical('xor', first, want_first))
            values = (compare.select(choose, left, right), compare.select(choose, li, ri))
            for slot, value in zip(following, values): store(slot, position, value, inner, pg)
            network_body += [lowerer.workspace_begin(slot) for slot in following]
            network_body.append(Instruction('for', attrs={'iv': chunk, 'extent': (padded + width - 1) // width,
                                                    'ordering_stage': (stage, distance)}, body=inner))
            current, following = following, current
            distance //= 2
        stage *= 2
    if block:
        transfer, iv = [], lowerer.value('i64')
        position = lowerer.emit(transfer, 'mul', 'i64', iv, const(transfer, width))
        pg = (lowerer.emit(transfer, 'arm_predicate', 'vpred',
                          lowerer.emit(transfer, 'sub', 'i64', const(transfer, block), position)) if vector else None)
        for source_slot, destination in zip(current, carry):
            store(destination, position, load(source_slot, position, transfer, pg), transfer, pg)
        network_body += [lowerer.workspace_begin(slot) for slot in carry]
        network_body.append(Instruction('for', attrs={'iv': iv, 'extent': (block + width - 1) // width}, body=transfer))
        row_body.append(Instruction('for', attrs={'iv': batch, 'extent': (length + block - 1) // block,
                                                'selection_block': block}, body=network_body))
        current = carry
    copy, index = [], lowerer.value('i64')
    for slot, result in zip(current, results):
        value = load(slot, index, copy)
        lowerer.materialized_store(result, at_axis(index), value, copy)
    row_body.append(Instruction('for', attrs={'iv': index, 'extent': kept}, body=copy))
    network = [Instruction('for', attrs={'iv': row, 'extent': math.prod(outer_shape)}, body=row_body)]
    if attrs['k'] is None and not attrs['descending']:
        from .bounded_order import domain_hint, guarded_order
        bins = domain_hint(lowerer, source)
        if bins is not None:
            return body + guarded_order(lowerer, source, results, slots[0][1], bins, network)
    body.extend(network)
    return body
