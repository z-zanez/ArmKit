"""Fill packed matrix operands during independent-output FP32 reductions."""
import math

from .lowering import Instruction, reduction_identity
from .integer import INTEGER_OPS


def vertical_group(group):
    return bool(group) and all(n.op in {'sum', 'max', 'min'} and n.dtype.value == 'f32'
        and len(n.args[0].shape) == 2 and n.attr('axis') == 0
        and all(type(d) is int and d > 0 for d in n.args[0].shape) for n in group)


def column_operand_use(operand, producer, axis):
    """Check that a matrix's independent lanes follow the producer's columns."""
    if operand.dtype.value not in {'bf16', 'f16', 'f32'} or len(operand.shape) != 2:
        return False
    node, converted = operand, operand.dtype.value == 'f32'
    while node is not producer:
        if node.op == 'after':
            node = node.args[1]
        elif node.op == 'transpose' and node.attr('axes') == (1, 0):
            axis = 1 - axis
            node = node.args[0]
        elif (node.op == 'cast' and not converted and node.dtype == operand.dtype
              and node.args[0].dtype.value == 'f32'):
            converted = True
            node = node.args[0]
        else:
            return False
    return converted and axis == 1


def packed_consumers(driver, group, producer, *, element_limit=16384):
    """Prove all uses are these reductions or compatible rounded matrix views."""
    if (not hasattr(driver, 'packed_read_operands') or driver.resident_matrices
            or driver.target.sme_bits != driver.target.sve_bits
            or producer.dtype.value != 'f32' or len(producer.shape) != 2
            or math.prod(producer.shape) <= 1
            or element_limit is not None and math.prod(producer.shape) > element_limit):
        return None

    from .consumer_frontier import column_frontier
    frontier=column_frontier(producer,group,users=driver.packing_consumers,
        outputs=driver.packing_outputs,once=driver.packing_once,
        completed=driver.completed_capture_effect,operand_dtypes=('bf16','f16'),
        allow_conversion=True,prepared=driver.packed_read_operands)
    if frontier is None or len(frontier.conversions)!=1:
        return None
    children = []
    for use in frontier.matrix_uses:
        operand,product,axis=use.operand,use.product,use.axis
        child, _, _ = driver.packed_child(product)
        schedule = child.schedule
        if (child.group_width != 2 or schedule.cache_block or schedule.panel_rows
                or schedule.panel_columns or schedule.direct_rhs):
            return None
        signature = (child.groups, child.lanes, schedule.packed_layout,
                     schedule.tile[axis] // child.lanes if schedule.packed_layout == 'tile-interleaved' else 1,
                     (child.a_bytes, child.b_bytes)[axis])
        children.append((operand, child, axis, signature))
    if len({entry[3] for entry in children}) != 1:
        return None
    return children


def _invariant_nodes(driver, producer):
    """At most two broadcast vectors from existing immutable phase snapshots."""
    length, width = producer.shape
    if length < 8:
        return ()
    simple = {'add', 'sub', 'mul', 'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select',
              'logical_and', 'logical_or', 'logical_xor', 'logical_not', 'cast'} | INTEGER_OPS
    views = {'reshape', 'transpose', 'broadcast_to'}
    stable = {}

    def captured(node):
        if node in stable:
            return stable[node]
        if len(stable) >= 128:
            return False, False
        stable[node] = False, False
        if node in driver.materialized and node not in driver.filling_materialized:
            result = True, True
        elif node in driver.region_values or node.op in {'constant', 'arange'}:
            result = True, False
        elif node.op == 'after' and driver.completed_capture_effect(node.args[0]):
            result = captured(node.args[1])
        elif node.op == 'gather':
            source = node.args[0]
            while source not in driver.materialized:
                if source.op == 'reshape':
                    source = source.args[0]
                elif source.op == 'after' and driver.completed_capture_effect(source.args[0]):
                    source = source.args[1]
                else:
                    break
            private = source in driver.materialized and source not in driver.filling_materialized
            result = private and all(captured(arg)[0] for arg in node.args[1:]), private
        elif node.op in simple | views:
            children = [captured(arg) for arg in node.args]
            result = all(safe for safe, _ in children), any(saved for _, saved in children)
        else:
            result = False, False
        stable[node] = result
        return result

    pending, seen, selected = [producer], set(), []
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if len(seen) > 128:
            return ()
        if (node.dtype.value == 'f32' and node.shape in {(width,), (1, width)}
                and captured(node) == (True, True)):
            selected.append(node)
            if len(selected) > 2:
                return ()
        elif node in driver.materialized or node in driver.region_values:
            continue
        elif node.op == 'after' and driver.completed_capture_effect(node.args[0]):
            pending.append(node.args[1])
        elif node.op in simple | {'broadcast_to', 'exp', 'log', 'tanh', 'sin', 'cos', 'abs', 'sqrt'}:
            # These paths preserve the producer's row/column coordinates.
            pending.extend(reversed(node.args))
    return tuple(selected)


def _invariant_cache(driver, producer, column, predicate, body):
    cache = {}
    for node in _invariant_nodes(driver, producer):
        indices = (column,) if len(node.shape) == 1 else (driver.const(body, 0), column)
        axis = len(node.shape)-1
        value = driver.vector_expression(node, indices, axis, predicate, body, {})
        cache[driver.group_key(node, indices, axis)] = value
    return cache


def _lower(driver, group, producer, plans):
    from .consumer_bfloat_stream import lower
    streamed = lower(driver, group, producer, plans)
    return streamed if streamed is not None else _materialized(driver, group, producer, plans)


def _materialized(driver, group, producer, plans):
    operand, child, axis, signature = plans[0]
    slot = driver.reserve_workspace(signature[-1])
    body = [Instruction('workspace_begin', attrs={'buffer': slot, 'consumer_packed_reduction': True})]
    base = driver.workspace_base(body, slot)
    child.operand_bases = (base, base)
    for node in group:
        driver.reserve_materialized(node)
        driver.reductions[node] = driver.materialized[node][0] // 4
        body.append(driver.workspace_begin(node))
    length, width = producer.shape
    outer, panel = [], driver.value('i64')
    col = driver.binary(outer, 'mul', panel, driver.const(outer, driver.lanes))
    pg = driver.emit(outer, 'arm_predicate', 'vpred', driver.binary(outer, 'sub', driver.const(outer, width), col))
    full = driver.emit(outer, 'arm_full_predicate', 'vpred')
    zero = driver.emit(outer, 'arm_splat_i32', 'vi32', driver.const(outer, 0, 'i32'))
    shift = driver.emit(outer, 'arm_splat_i32', 'vi32', driver.const(outer, 16, 'i32'))
    initials = tuple(driver.emit(outer, 'arm_splat', 'vf32', driver.const(outer, reduction_identity(n), 'f32'))
                     for n in group)
    anchor = driver.group_anchor(producer)
    invariant = _invariant_cache(driver, producer, col, pg, outer)

    def values_at(rows, block):
        coordinates = [(row, col) for row in rows]
        if anchor is not None and len(rows) > 1:
            return driver.group_expressions(producer, anchor, coordinates, 1, pg, block, cache=invariant)
        return [driver.vector_expression(producer, indices, 1, pg, block, dict(invariant)) for indices in coordinates]

    def consume(rows, values, updates, block):
        # Reductions retain FP32 and K order; only the separate matrix use rounds.
        for value in values:
            updates = tuple(driver.emit(block, {'sum': 'arm_add', 'max': 'arm_maximum', 'min': 'arm_minimum'}[n.op],
                                        'vf32', pg, acc, value) for n, acc in zip(group, updates))
        bits = []
        for value in values:
            rounded = driver.emit(block, 'arm_bfloat_round' if operand.dtype.value == 'bf16' else 'arm_half_round',
                                  'vf32', pg, value)
            raw = driver.emit(block, 'arm_half_bits', 'vi32', pg, rounded, storage=operand.dtype.value)
            bits.append(driver.emit(block, 'arm_integer_select', 'vi32', full, pg, raw, zero))
        for index in range(0, len(values), 2):
            high = bits[index + 1] if index + 1 < len(bits) else zero
            high = driver.emit(block, 'arm_integer_shift_left', 'vi32', full, high, shift)
            packed = driver.emit(block, 'arm_integer_bit_or', 'vi32', full, bits[index], high)
            reduction_group = driver.emit(block, 'idiv', 'i64', rows[index], driver.const(block, 2))
            offset = child.offset(block, panel, reduction_group, driver.const(block, 0), driver.const(block, 0),
                                  0 if axis == 0 else child.b_base)
            offset = driver.emit(block, 'idiv', 'i64', offset, driver.const(block, 4))
            block.append(Instruction('arm_workspace_store_i32', args=(full, offset, packed),
                                     attrs={'consumer_packed_reduction': True}))
        return updates

    unroll = 4
    if length >= unroll:
        inner, chunk = [], driver.value('i64')
        first = driver.binary(inner, 'mul', chunk, driver.const(inner, unroll))
        rows = [driver.binary(inner, 'add', first, driver.const(inner, i)) for i in range(unroll)]
        accs = tuple(driver.value('vf32') for _ in group)
        results = tuple(driver.value('vf32') for _ in group)
        updates = consume(rows, values_at(rows, inner), accs, inner)
        outer.append(Instruction('reduce_group', args=updates, attrs={'iv': chunk, 'extent': length // unroll,
                                  'accs': accs, 'results': results, 'initials': initials}, body=inner))
    else:
        results = initials
    if length % unroll:
        rows = [driver.const(outer, i) for i in range(length // unroll * unroll, length)]
        results = consume(rows, values_at(rows, outer), results, outer)
    for node, value in zip(group, results):
        offset = driver.binary(outer, 'add', col, driver.workspace_base(outer, driver.reductions[node] * 4, unit=4))
        outer.append(Instruction('arm_workspace_store', args=(pg, offset, value)))
    body.append(Instruction('for', attrs={'iv': panel, 'extent': (width + driver.lanes - 1) // driver.lanes}, body=outer))
    for operand, _, _, _ in plans:
        driver.packed_read_operands[operand] = slot
    if plans[0][0].dtype.value == 'bf16':
        from .branch_consumers import lower_exp_consumers
        from .native_bfloat import pack_exp_consumers
        return pack_exp_consumers(driver, lower_exp_consumers(driver, body))
    return body


def lower_packed_consumer(driver, group, cached, *, once=()):
    if not driver.region_vectorize or not vertical_group(group) or len(cached) != 1 or any(n in once for n in group):
        return None
    plans = packed_consumers(driver, group, cached[0])
    return None if plans is None else _lower(driver, group, cached[0], plans)


def _ready_pointwise_map(driver, producer):
    from .partition import POINTWISE

    if producer.op not in POINTWISE or producer.op in {'after', 'broadcast_to'}:
        return False
    pending, seen = [producer], set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node in driver.filling_materialized:
            return False
        if node in driver.materialized or node in driver.region_values:
            continue
        if node.op in {'constant', 'arange', 'input'}:
            continue
        if node.op == 'after':
            if not driver.completed_capture_effect(node.args[0]):
                return False
            pending.append(node.args[1])
        elif node.op in POINTWISE or node.op in {'reshape', 'transpose'}:
            pending.extend(node.args)
        else:
            return False
    return True


def lower_uncached_stream(driver, group, cached, *, once=()):
    """Share a closed column traversal between reductions and packed operands."""
    if (cached or not driver.region_vectorize or not vertical_group(group)
            or any(n in once for n in group)):
        return None
    producer = group[0].args[0]
    while producer.op == 'after' and driver.completed_capture_effect(producer.args[0]):
        producer = producer.args[1]
    if producer in driver.materialized or producer in once:
        return None
    legacy = producer.op in {'exp', 'log', 'tanh'} and math.prod(producer.shape) > 16384
    if not legacy and not _ready_pointwise_map(driver, producer):
        return None
    plans = packed_consumers(driver, group, producer, element_limit=None)
    return None if plans is None else _lower(driver, group, producer, plans)
