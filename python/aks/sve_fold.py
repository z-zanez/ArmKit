"""Ordered FP32 overlap-add across independent vector lanes."""
from .lowering import Instruction
from .sve_window import pure_sources


def lower(driver, node, indices, axis, predicate, body):
    source, folded = node.args[0], node.attr('axis')
    if axis < 0 or axis == folded or source.dtype.value != 'f32':
        return None
    sources = pure_sources(driver, source)
    if sources is None:
        return None
    zero = driver.emit(body, 'arm_splat', 'vf32', driver.const(body, 0., 'f32'))
    positions, taps = source.shape[folded], source.shape[-1]
    if not positions or not taps:
        return zero
    inner = []
    tap, acc = driver.value('i64'), driver.value('vf32')
    delta = driver.binary(body, 'add', indices[folded], driver.const(body, node.attr('padding')[0]))
    tap_offset = driver.binary(inner, 'mul', tap, driver.const(body, node.attr('dilation')))
    delta = driver.binary(inner, 'sub', delta, tap_offset)
    stride = node.attr('stride')
    divisor = driver.const(body, stride)
    position = delta if stride == 1 else driver.binary(inner, 'idiv', delta, divisor)
    first = driver.const(body, 0)
    valid = driver.emit(inner, 'and', 'bool',
                        driver.binary(inner, 'ge', delta, first, 'bool'),
                        driver.binary(inner, 'lt', position, driver.const(body, positions), 'bool'))
    if stride != 1:
        remainder = driver.binary(inner, 'rem', delta, divisor)
        valid = driver.emit(inner, 'and', 'bool', valid, driver.binary(inner, 'eq', remainder, first, 'bool'))
    coordinates = [*indices, tap]
    coordinates[folded] = driver.emit(inner, 'select', 'i64', valid, position, first)
    count = driver.emit(inner, 'select', 'i64', valid, driver.const(body, driver.lanes), first)
    enabled = driver.emit(inner, 'arm_predicate', 'vpred', count)
    active = driver.emit(inner, 'arm_logical_and', 'vpred', predicate, predicate, enabled)
    # Each valid patch element is consumed by exactly one output position.
    # Read its actual stride and avoid copying the entire input for one use.
    saved = getattr(driver, 'direct_read_views', ())
    driver.direct_read_views = frozenset(saved) | sources
    try:
        term = driver.vector_expression(source, tuple(coordinates), axis, active, inner, {})
    finally:
        driver.direct_read_views = saved
    total = driver.emit(inner, 'arm_add', 'vf32', active, acc, term)
    update = driver.emit(inner, 'arm_select', 'vf32', predicate, active, total, acc)
    result = driver.value('vf32')
    body.append(Instruction('reduce', result, (update,), {'iv': tap, 'acc': acc,
                                                          'extent': taps, 'initial': zero}, inner))
    return result
