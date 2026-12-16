"""Turn proven unit-index private accesses into guarded contiguous vectors."""

from .lowering import Instruction
from .sve_reference import _increments, _safe_expression


def bounded_origin(lowerer, indexed, first, predicate, body):
    """A nonnegative unit-index vector cannot reenter storage after its end."""
    from .reference_ranges import interval
    if indexed.dtype.value != 'i32':
        return None
    span = interval(indexed, {}, getattr(lowerer, 'reference_ranges', {}))
    if span is None or span.low < 0 or span.high >= 2**31:
        return None
    # With a nonnegative unit origin, any in-bounds lane implies the origin
    # itself is in bounds. Empty masks use the allocation's first element.
    zero = lowerer.const(body, 0)
    active = lowerer.emit(body, 'arm_any', 'bool', predicate)
    return lowerer.emit(body, 'select', 'i64', active, first, zero)


def origin(lowerer, indexed, coordinates, axis, extent, body, *, masked_tail=False):
    if (extent < (1 if masked_tail else lowerer.lanes)
            or _increments(lowerer).increment(indexed, axis) != 1
            or not _safe_expression(lowerer, indexed)):
        return None
    first = lowerer.cast(body, lowerer.expression(indexed, coordinates, body, {}), 'i64')
    low = lowerer.binary(body, 'ge', first, lowerer.const(body, 0), 'bool')
    # Callers already mask each lane against the allocation. Keep the scalar
    # base inside storage and the complete index vector free of INT32 wrapping.
    limit = (min(extent - 1, 2**31 - lowerer.lanes) if masked_tail
             else min(extent, 2**31) - lowerer.lanes)
    high = lowerer.binary(body, 'le', first, lowerer.const(body, limit), 'bool')
    return first, lowerer.binary(body, 'and', low, high, 'bool')


def uniform(lowerer, node, source, axis, predicate, index, fallback, body):
    indexed = node.args[1]
    shift = len(node.shape) - len(indexed.shape)
    direction = axis - shift if axis >= shift else -1
    base, storage = lowerer.materialized[source]
    # Short vectors cannot reliably amortize the empty-predicate branch.
    if (axis < 0 or node.shape[axis] < lowerer.lanes
            or node.dtype.value not in {'f32', 'i32'} or storage != node.dtype.value
            or source in lowerer.filling_materialized
            or _increments(lowerer).increment(indexed, direction) != 0):
        return None
    active = lowerer.emit(body, 'arm_any', 'bool', predicate)
    scalar, vector = ('f32', 'vf32') if storage == 'f32' else ('i32', 'vi32')
    yes = []
    first = lowerer.cast(yes, lowerer.emit(yes, 'arm_extract', 'i32', predicate, index), 'i64')
    address = lowerer.binary(yes, 'add', lowerer.workspace_base(yes, base),
                             lowerer.binary(yes, 'mul', first, lowerer.const(yes, 4)))
    loaded = lowerer.emit(yes, 'workspace_load', scalar, address)
    result = lowerer.value(scalar)
    zero = lowerer.const(body, 0, scalar)
    body.append(Instruction('if_value', result, (active, loaded, zero),
                            attrs={'private_uniform_read': True}, body=yes))
    value = lowerer.emit(body, 'arm_splat' if scalar == 'f32' else 'arm_splat_i32', vector, result)
    return lowerer.emit(body, 'arm_select' if scalar == 'f32' else 'arm_integer_select',
                        vector, predicate, predicate, value, fallback)


def gather(lowerer, node, source, coordinates, axis, predicate, index, fallback, body):
    value = uniform(lowerer, node, source, axis, predicate, index, fallback, body)
    if value is not None:
        return value
    indexed = node.args[1]
    shift = len(node.shape) - len(indexed.shape)
    plan = origin(lowerer, indexed, coordinates[shift:], axis - shift if axis >= shift else -1,
                  node.args[0].shape[0], body)
    if plan is None:
        return None
    first, guard = plan
    from .reference_ranges import interval
    ranges = getattr(lowerer, 'private_read_ranges', None)
    span = interval(indexed, {}, ranges, effect_values=True) if ranges else None
    in_bounds = span is not None and 0 <= span.low and span.high < node.args[0].shape[0]
    bounded = first if in_bounds else bounded_origin(lowerer, indexed, first, predicate, body)
    base, storage = lowerer.materialized[source]
    size = {'f32': 4, 'i32': 4, 'f16': 2, 'bf16': 2}[storage]
    yes, no = [], []
    address = lowerer.binary(yes, 'add', lowerer.workspace_base(yes, base),
                            lowerer.binary(yes, 'mul', first if bounded is None else bounded,
                                           lowerer.const(yes, size)))
    dtype = 'vpred' if node.dtype.value == 'bool' else ('vf32' if node.dtype.floating else 'vi32')
    direct = lowerer.emit(yes, 'arm_gather', dtype, predicate, index, fallback,
                          lowerer.const(yes, 1), address, dynamic_workspace=True,
                          memory_storage=storage, storage=node.dtype.value, unit_stride=True)
    if bounded is not None:
        body.extend(yes)
        return direct
    indirect = lowerer.emit(no, 'arm_gather', dtype, predicate, index, fallback,
                            lowerer.const(no, 1), lowerer.workspace_base(no, base),
                            dynamic_workspace=True, memory_storage=storage, storage=node.dtype.value)
    result = lowerer.value(dtype)
    body.append(Instruction('if_values', args=(guard, direct, indirect),
                            attrs={'results': (result,), 'then_count': len(yes)}, body=yes + no))
    return result
