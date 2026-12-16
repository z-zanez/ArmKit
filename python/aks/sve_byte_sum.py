"""Select byte-lane arithmetic for integer sums over widened storage."""
import math

from .lowering import Instruction
from .sve_integer_reduce import horizontal_values


def _literal(node, value):
    return node.op == 'constant' and not node.shape and node.attr('value') == value


def _byte_terms(term):
    # Integer abs(x) is represented as select(x < 0, x * -1, x).
    if term.op == 'select':
        test, negated, value = term.args
        if (value.op != 'sub' or test.op != 'lt' or test.args[0] is not value
                or not _literal(test.args[1], 0) or negated.op != 'mul'
                or negated.args[0] is not value or not _literal(negated.args[1], -1)):
            return None
        operation, args = 'difference', value.args
    elif term.op == 'mul':
        operation, args = 'product', term.args
    else:
        operation, args = 'widen', (term,)
    if any(a.op != 'cast' or a.dtype.value != 'i32' or a.shape != term.shape for a in args):
        return None
    reads = tuple(a.args[0] for a in args)
    if (reads[0].dtype.value not in {'i8', 'u8'}
            or any(a.dtype != reads[0].dtype or a.op not in {'input', 'index', 'transpose'} for a in reads)):
        return None
    return operation, reads


def lower(driver):
    if (len(driver.kernel.outputs) != 1 or driver.region_plan or driver.buffer_refs
            or not driver.region_vectorize or driver.schedule.vector_loop != 'masked'):
        return None
    root = driver.kernel.outputs[0]
    if root.op != 'sum' or root.dtype.value != 'i32':
        return None
    term = root.args[0]
    axis = root.attr('axis')
    if (axis != len(term.shape)-1 or term.shape[axis] < driver.lanes
            or set(driver.materialized) - {root} or driver.preparations):
        return None
    match = _byte_terms(term)
    if match is None:
        return None
    operation, reads = match
    # Only pure affine input views can be loaded from the public input buffers.
    for read in reads:
        view = read
        while view.op in {'index', 'transpose'}:
            view = view.args[0]
        if view.op != 'input':
            return None
    guard = []
    unit = driver.const(guard, 1)
    ready = None
    for view in dict.fromkeys(reads):
        stride = driver.view_stride(view, axis, guard)
        test = driver.binary(guard, 'eq', stride, unit, 'bool')
        ready = test if ready is None else driver.binary(guard, 'and', ready, test, 'bool')
    fast_row, slow_row = driver.value('i64'), driver.value('i64')
    fast, step, slow = [], [], []
    prefix = term.shape[:-1]
    indices = driver.unravel(prefix, fast_row, fast)
    chunk = driver.value('i64')
    length, width = term.shape[-1], 4 * driver.lanes
    col = driver.binary(step, 'mul', chunk, driver.const(step, width))
    mask = driver.emit(step, 'arm_predicate_bytes', 'vpred8',
                       driver.binary(step, 'sub', driver.const(step, length), col))
    loaded = {}
    for view in dict.fromkeys(reads):
        addr = driver.view_offset(view, (*indices, col), step)
        leaf, _ = driver.view(view)
        loaded[view] = driver.emit(step, 'arm_byte_words', 'vi32', mask, addr, input=driver.inputs[leaf])
    left = loaded[reads[0]]
    signed = reads[0].dtype.value == 'i8'
    if operation == 'product':
        right = loaded[reads[1]]
    else:
        right = driver.emit(fast, 'arm_splat_i32', 'vi32', driver.const(fast, 0x01010101, 'i32'))
        if operation == 'difference':
            # The unsigned magnitude of two signed bytes can be as large as 255.
            left = driver.emit(step, 'arm_byte_absdiff', 'vi32', mask, left, loaded[reads[1]], signed=signed)
            signed = False
    zero = driver.emit(fast, 'arm_splat_i32', 'vi32', driver.const(fast, 0, 'i32'))
    acc, result = driver.value('vi32'), driver.value('vi32')
    value = driver.emit(step, 'arm_byte_dot', 'vi32', acc, left, right, signed=signed)
    fast.append(Instruction('reduce_group', args=(value,), attrs=dict(iv=chunk, extent=(length+width-1)//width,
                accs=(acc,), results=(result,), initials=(zero,)), body=step))
    all_lanes = driver.emit(fast, 'arm_predicate', 'vpred', driver.const(fast, driver.lanes))
    total = driver.emit(fast, 'arm_horizontal_sum_i32', 'i32', all_lanes, result)
    previous = getattr(driver, 'direct_read_views', ())
    driver.direct_read_views = set(reads)
    try:
        other, = horizontal_values(driver, (root,), driver.unravel(prefix, slow_row, slow), slow)
    finally:
        driver.direct_read_views = previous
    rows = []
    for row, block, output in ((fast_row, fast, total), (slow_row, slow, other)):
        block.append(Instruction('store', args=(row, output), attrs=dict(output=0)))
        rows.append(Instruction('for', attrs=dict(iv=row, extent=math.prod(prefix)), body=block))
    driver.workspace_buffers.clear()
    guard.append(Instruction('if_values', args=(ready,), attrs=dict(results=(), then_count=1), body=rows))
    return driver.make_program(guard, workspace_bytes=0)
