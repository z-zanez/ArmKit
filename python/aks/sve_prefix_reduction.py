"""Stream reductions whose zero-count mask stays false after its first hit."""

from math import prod

from .lowering import Instruction


def _zero(node):
    return node.op == 'constant' and not node.shape and node.attr('value') == 0


def _prefix(output):
    if output.op != 'sum' or output.dtype.value != 'i32':
        return None
    selected = output.args[0]
    if selected.op != 'select':
        return None
    condition, value, alternate = selected.args
    if condition.op == 'ne':
        value, alternate = alternate, value
    if condition.op not in {'eq', 'ne'} or not _zero(alternate):
        return None
    scan, zero = condition.args
    if _zero(scan):
        scan, zero = zero, scan
    if scan.op != 'cumsum' or not _zero(zero) or scan.attr('reverse'):
        return None
    axis = output.attr('axis')
    if (axis != len(selected.shape) - 1 or scan.attr('axis') != axis
            or scan.shape != selected.shape or value.shape != selected.shape):
        return None
    flag = scan.args[0]
    if (flag.op != 'cast' or flag.dtype.value != 'i32'
            or flag.args[0].dtype.value != 'bool' or flag.args[0].shape != scan.shape):
        return None
    # With at most this many ones, a nonzero prefix cannot wrap back to zero.
    if not 0 < scan.shape[axis] <= 2**31 - 1:
        return None
    return scan, flag.args[0], value


def lower(driver):
    if (len(driver.kernel.outputs) != 1 or not driver.region_vectorize
            or driver.schedule.output_layout != 'contiguous'):
        return None
    output, = driver.kernel.outputs
    match = _prefix(output)
    if match is None:
        return None
    scan, flag, value = match
    condition = output.args[0].args[0]
    if any(node is not condition and any(arg is scan for arg in node.args)
           for node in driver.kernel.nodes):
        return None
    allowed = {'input', 'constant', 'add', 'sub', 'mul', 'lt', 'le', 'gt', 'ge',
               'ne', 'eq', 'logical_and', 'logical_or', 'logical_not', 'cast', 'select'}
    if (any(n.op not in allowed and n is not output and n is not scan for n in driver.kernel.nodes)
            or set(driver.materialized) != {scan, output} or driver.preparations
            or set(driver.workspace_buffers) != {driver.materialized[n][0] for n in (scan, output)}):
        return None

    axis, length = output.attr('axis'), scan.shape[-1]
    outer, step = [], []
    row, chunk = driver.value('i64'), driver.value('i64')
    indices = driver.unravel(scan.shape[:-1], row, outer)
    start = driver.binary(step, 'mul', chunk, driver.const(step, driver.lanes))
    whole = length % driver.lanes == 0
    if whole:
        pg = driver.emit(step, 'arm_full_predicate', 'vpred')
    else:
        remaining = driver.binary(step, 'sub', driver.const(step, length), start)
        pg = driver.emit(step, 'arm_predicate', 'vpred', remaining)
    coords = (*indices, start)
    previous = getattr(driver, 'direct_read_views', ())
    driver.direct_read_views = set(driver.kernel.inputs)
    product = value.op == 'mul' and all(arg.shape == value.shape and arg.dtype.value == 'i32'
                                        for arg in value.args)
    try:
        cache = {}
        matches = driver.vector_expression(flag, coords, axis, pg, step, cache)
        terms = tuple(driver.vector_expression(arg, coords, axis, pg, step, cache)
                      for arg in (value.args if product else (value,)))
    finally:
        driver.direct_read_views = previous
    active = driver.emit(step, 'arm_prefix_until', 'vpred', pg, matches,
                         inclusive=scan.attr('exclusive'))
    # Logical operations and broadcast values can leave inactive lanes set.
    if not whole:
        matches = driver.emit(step, 'arm_logical_and', 'vpred', pg, matches, pg)
    stop = driver.emit(step, 'arm_any', 'bool', matches)
    acc, result = driver.value('vi32'), driver.value('vi32')
    update = driver.emit(step, 'arm_masked_mla_i32' if product else 'arm_masked_add_i32',
                         'vi32', active, acc, *terms)
    zero = driver.emit(outer, 'arm_splat_i32', 'vi32', driver.const(outer, 0, 'i32'))
    outer.append(Instruction('reduce', result, (update, stop), {
        'iv': chunk, 'acc': acc, 'extent': (length + driver.lanes - 1) // driver.lanes,
        'initial': zero, 'stop_after_update': True}, step))
    full = driver.emit(outer, 'arm_full_predicate', 'vpred')
    total = driver.emit(outer, 'arm_horizontal_sum_i32', 'i32', full, result)
    outer.append(Instruction('store', args=(row, total), attrs={'output': 0}))
    driver.workspace_buffers.clear()
    driver.materialized.clear()
    driver.reductions.clear()
    driver.workspace_bytes = driver.workspace_floats = 0
    return driver.make_program([Instruction('for', attrs={
        'iv': row, 'extent': prod(scan.shape[:-1])}, body=outer)])
