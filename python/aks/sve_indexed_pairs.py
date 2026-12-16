"""Keep disjoint pairs of loop-carried state elements in SVE registers."""
from functools import lru_cache
import math

from .control_flow import loop_key
from .indexed_pairs import analyze
from .ir import input_tensor
from .lowering import Instruction


def lower(lowerer, node):
    if not lowerer.region_vectorize or lowerer.schedule.math_mode != 'strict':
        return None
    if not node.shape or type(node.shape[-1]) is not int or node.shape[-1] < 4*lowerer.lanes:
        return None
    key = loop_key(node)
    if key in lowerer.loop_states:
        lowerer.materialized[node] = lowerer.materialized[lowerer.loop_states[key][node.attr('output_index')]]
        return []
    region = lowerer.loop_body(node)
    stages = analyze(node, region)
    if stages is None:
        return None
    slots, body = [], []
    for index, initial in enumerate(node.args[1:1+len(region.outputs)]):
        slot = input_tensor('paired_state_' + str(index), node.shape, 'f32')
        lowerer.reserve_materialized(slot)
        slots.append(slot)
    from .output_fusion import output_groups
    for group in output_groups(node.args[1:1+len(region.outputs)], lowerer.materialized):
        if len(group) == 1:
            index, source = group[0]
            body += lowerer.copy_to_materialized(source, slots[index])
        else:
            body += lowerer.update_materialized_group(tuple(source for _, source in group),
                tuple(slots[index] for index, _ in group), inplace=False)
    lowerer.loop_states[key] = tuple(slots)
    lowerer.materialized[node] = lowerer.materialized[slots[node.attr('output_index')]]
    # If all dependencies stay inside one vector, even the boundaries
    # between stages need no state writeback.
    if lane_local(stages, lowerer.lanes):
        return body + lane_loop(lowerer, node.shape, slots, stages)
    cursor = 0
    while cursor < len(stages):
        group = stages[cursor:cursor+1]
        if cursor+1 < len(stages) and abs(stages[cursor].bit - stages[cursor+1].bit) == 1:
            group = stages[cursor:cursor+2]
        body += tile(lowerer, node.shape, slots, group)
        cursor += len(group)
    return body


def lane_local(stages, lanes):
    def uses_table(expr):
        if expr[0] == 'table':
            return True
        return any(uses_table(arg) for arg in expr[1:] if isinstance(arg, tuple))

    return (lanes & (lanes - 1) == 0 and
            all((1 << s.bit) < lanes and not any(map(uses_table, s.outputs)) for s in stages))


def lane_loop(lowerer, shape, slots, stages):
    lanes = lowerer.lanes
    setup, body = [], []
    chunk = lowerer.value('i64')
    pg = lowerer.emit(setup, 'arm_full_predicate', 'vpred')
    index = lowerer.emit(setup, 'arm_index_i32', 'vi32', lowerer.const(setup, 0, 'i32'),
                         lowerer.const(setup, 1, 'i32'))

    @lru_cache(None)
    def integer(value):
        return lowerer.emit(setup, 'arm_splat_i32', 'vi32', lowerer.const(setup, value, 'i32'))

    @lru_cache(None)
    def mapping(mask, flips):
        value = index
        if mask != lanes - 1:
            value = lowerer.emit(setup, 'arm_integer_bit_and', 'vi32', pg, value, integer(mask))
        if flips:
            value = lowerer.emit(setup, 'arm_integer_bit_xor', 'vi32', pg, value, integer(flips))
        return value

    @lru_cache(None)
    def choose_low(bit):
        return lowerer.emit(setup, 'arm_integer_eq', 'vpred', pg, mapping(1 << bit, 0), integer(0))

    @lru_cache(None)
    def constant(literal):
        return lowerer.emit(setup, 'arm_splat', 'vf32', lowerer.const(setup, float.fromhex(literal), 'f32'))

    offset = lowerer.binary(body, 'mul', chunk, lowerer.const(body, lanes))
    bases = tuple(lowerer.materialized[slot][0] for slot in slots)
    pointers = tuple(lowerer.binary(body, 'add', lowerer.workspace_base(body, base, unit=4), offset)
                     for base in bases)
    values = tuple(lowerer.emit(body, 'arm_workspace_load', 'vf32', pg, ptr, splat=False) for ptr in pointers)
    for stage in stages:
        @lru_cache(None)
        def evaluate(expr):
            op, *args = expr
            if op == 'read':
                state, mask, flips = args
                mask &= lanes - 1
                if mask == lanes - 1 and not flips:
                    return values[state]
                bits = lowerer.emit(body, 'arm_reinterpret_i32', 'vi32', values[state])
                permuted = lowerer.emit(body, 'arm_table_i32', 'vi32', bits, mapping(mask, flips))
                return lowerer.emit(body, 'arm_reinterpret_f32', 'vf32', permuted)
            if op == 'select':
                return lowerer.emit(body, 'arm_select', 'vf32', pg, choose_low(stage.bit),
                                    evaluate(args[0]), evaluate(args[1]))
            if op == 'constant':
                return constant(args[0])
            return lowerer.emit(body, 'arm_' + op, 'vf32', pg, evaluate(args[0]), evaluate(args[1]))

        values = tuple(map(evaluate, stage.outputs))
    for ptr, value in zip(pointers, values):
        body.append(Instruction('arm_workspace_store', args=(pg, ptr, value)))
    setup.append(Instruction('workspace_touch', attrs={'buffers': bases}))
    setup.append(Instruction('for', attrs={'iv': chunk, 'extent': math.prod(shape) // lanes,
                             'register_pair_stages': len(stages), 'unroll': False}, body=body))
    return setup


def tile(lowerer, shape, slots, stages):
    depth = len(stages)
    lowest = min(stage.bit for stage in stages)
    quarter = 1 << lowest
    count = math.prod(shape) >> depth
    body, chunk = [], lowerer.value('i64')
    start = lowerer.binary(body, 'mul', chunk, lowerer.const(body, lowerer.lanes))
    remaining = lowerer.binary(body, 'sub', lowerer.const(body, count), start)
    predicate = lowerer.emit(body, 'arm_predicate', 'vpred', remaining)

    @lru_cache(None)
    def integer(value):
        return lowerer.emit(body, 'arm_splat_i32', 'vi32', lowerer.const(body, value, 'i32'))

    def index_op(op, left, right):
        return lowerer.emit(body, 'arm_integer_' + op, 'vi32', predicate, left, right)

    def arithmetic(op, left, right):
        return lowerer.emit(body, 'arm_' + op, 'vf32', predicate, left, right)

    positions = lowerer.emit(body, 'arm_index_i32', 'vi32', lowerer.cast(body, start, 'i32'),
                            lowerer.const(body, 1, 'i32'))
    offset = index_op('bit_and', positions, integer(quarter-1))
    group = index_op('shift_right', positions, integer(lowest))
    first = index_op('add', index_op('shift_left', group, integer(lowest+depth)), offset)
    zero = lowerer.emit(body, 'arm_splat', 'vf32', lowerer.const(body, 0., 'f32'))
    addresses = {}
    contiguous = quarter % lowerer.lanes == 0
    scalar_first = None
    if contiguous:
        groups = lowerer.emit(body, 'idiv', 'i64', start, lowerer.const(body, quarter))
        within = lowerer.emit(body, 'rem', 'i64', start, lowerer.const(body, quarter))
        scalar_first = lowerer.binary(body, 'add', lowerer.binary(body, 'mul', groups,
                                      lowerer.const(body, quarter << depth)), within)
    def load(part):
        indexed = index_op('add', first, integer(part*quarter))
        parts, pointers = [], []
        for slot in slots:
            base, _ = lowerer.materialized[slot]
            if contiguous:
                address = lowerer.binary(body, 'add', lowerer.workspace_base(body, base, unit=4),
                    lowerer.binary(body, 'add', scalar_first, lowerer.const(body, part*quarter)))
                value = lowerer.emit(body, 'arm_workspace_load', 'vf32', predicate, address, splat=False)
            else:
                address = indexed
                value = lowerer.emit(body, 'arm_gather', 'vf32', predicate, indexed, zero,
                    lowerer.const(body, 1), workspace=base, storage='f32', _workspace_base=base)
            parts.append(value)
            pointers.append(address)
        addresses[part] = pointers
        return tuple(parts)

    def store(part, pair):
        for axis, value in enumerate(pair):
            base, _ = lowerer.materialized[slots[axis]]
            if contiguous:
                body.append(Instruction('arm_workspace_store', args=(predicate, addresses[part][axis], value)))
            else:
                body.append(Instruction('arm_scatter_store', args=(predicate, addresses[part][axis], value),
                    attrs={'workspace': base, 'storage': 'f32', '_workspace_base': base}))

    # The first element of each tile has zeroes in all its stage bits.
    # Constant-table coordinates shared by both outputs are emitted once.
    tile_mask = ((1 << depth)-1) << lowest

    @lru_cache(None)
    def coefficient(name, extent, mask, flips, shift):
        if mask == 0:
            coordinate = integer(flips)
        else:
            if mask == quarter-1:
                coordinate = offset
            else:
                coordinate = index_op('bit_and', first, integer(mask))
            if flips:
                coordinate = index_op('bit_xor', coordinate, integer(flips))
        if shift:
            coordinate = index_op('shift_left', coordinate, integer(shift))
        return lowerer.emit(body, 'arm_gather', 'vf32', predicate, coordinate, zero,
                            lowerer.const(body, 1), table=name, index_extent=extent, storage='f32')

    @lru_cache(None)
    def literal(value):
        return lowerer.emit(body, 'arm_splat', 'vf32', lowerer.const(body, float.fromhex(value), 'f32'))

    @lru_cache(None)
    def compute(op, left, right):
        return arithmetic(op, left, right)

    values = {}
    initial = lru_cache(None)(load)
    for i, stage in enumerate(stages):
        stride = 1 << (stage.bit-lowest)
        following = {}
        def evaluate(expr, part):
            op, *args = expr
            if op == 'read':
                axis, mask, flips = args
                sibling = ((part & (mask >> lowest)) ^ (flips >> lowest))
                return (initial(sibling) if i == 0 else values[sibling])[axis]
            if op == 'select':
                return evaluate(args[bool(part & stride)], part)
            if op == 'constant':
                return literal(args[0])
            if op == 'table':
                name, extent, mask, flips, shift = args
                return coefficient(name, extent, mask & ~tile_mask,
                                   ((part * quarter) & mask) ^ flips, shift)
            return compute(op, evaluate(args[0], part), evaluate(args[1], part))

        for lo in range(1 << depth):
            if lo & stride:
                continue
            hi = lo | stride
            # Read all output expressions for the pair before either destructive store.
            both = [tuple(evaluate(expr, p) for expr in stage.outputs) for p in (lo, hi)]
            for part, result in zip((lo, hi), both):
                if i+1 == depth:
                    if part not in addresses:
                        # Some formulas only read the opposite component or a subset.
                        initial(part)
                    store(part, result)
                else:
                    following[part] = result
        values = following
    bases = tuple(lowerer.materialized[slot][0] for slot in slots)
    return [Instruction('workspace_touch', attrs={'buffers': bases}),
            Instruction('for', attrs={'iv': chunk, 'extent': (count+lowerer.lanes-1)//lowerer.lanes,
                                      'register_pair_stages': depth, 'unroll': False}, body=body)]
