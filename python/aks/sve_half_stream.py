"""Dense half-precision expressions with optional rectangular prefix masks."""

import math

from .lowering import Instruction
from .sve_take import _masked_run


def _rectangle(mask, size):
    width = None
    bounds = {}
    pending = [mask]
    while pending:
        test = pending.pop()
        if test.op == 'logical_and':
            pending.extend(test.args)
            continue
        if test.op not in ('lt', 'le'):
            return None
        coord, limit = test.args
        if limit.op != 'constant' or limit.shape or coord.dtype.value != 'i32':
            return None
        shift = 0
        if coord.op in ('add', 'sub'):
            offset = coord.args[1]
            if offset.op != 'constant' or offset.shape:
                return None
            shift = offset.attr('value') * (1 if coord.op == 'add' else -1)
            coord = coord.args[0]
        if coord.op not in ('floor_div', 'modulo'):
            return None
        pos, period = coord.args
        if (pos.op != 'arange' or pos.shape != (size,) or pos.attr('start') != 0
                or pos.attr('step') != 1 or period.op != 'constant' or period.shape):
            return None
        stride = period.attr('value')
        if stride <= 0 or size % stride or width not in (None, stride):
            return None
        width = stride
        extent = width if coord.op == 'modulo' else size // width
        if not -(2**31) <= shift <= 2**31 - extent:
            return None
        stop = limit.attr('value') + (test.op == 'le') - shift
        bounds[coord.op] = min(bounds.get(coord.op, extent), stop)
    rows = bounds.get('floor_div', size // width)
    cols = bounds.get('modulo', width)
    if rows > 0 and cols > 0:
        return width, rows, cols


def _leaf(node):
    while node.op == 'reshape':
        node = node.args[0]
    return node


def _peel_tail(cols, span, lanes, loads, arithmetic):
    # An unrolled masked vector can keep both a load and a store predicate
    # live. Count only the repeated body after peeling. The final masked
    # vector is emitted once, outside the loop. Bound both the instruction
    # footprint and the number of distinct input vectors per iteration.
    vectors = (span + lanes - 1) // lanes
    full_vectors = cols // lanes
    return (cols < span and 2 * vectors > 8 and loads <= 8
            and full_vectors * (loads + arithmetic + 1) <= 128)


def lower(d, output, fallback):
    if (output.dtype.value != 'f16' or d.schedule.matrix_engine != 'sve' or d.region_plan
            or d.buffer_refs or not d.region_vectorize or d.materialized or d.packed_views
            or d.schedule.output_layout != 'contiguous' or not d.kernel.inputs):
        return fallback
    size = math.prod(output.shape)
    if not 0 < size < 2**31:
        return fallback
    root = _leaf(output)
    mask, fill = None, None
    width, rows, cols = size, 1, size
    if root.op == 'select':
        mask, root, fill = root.args
        if mask.shape != (size,) or fill.op != 'constant' or fill.shape:
            return fallback
        domain = _rectangle(mask, size)
        if domain is None:
            return fallback
        width, rows, cols = domain
    reads, seen, todo = {}, set(), [root]
    while todo:
        node = todo.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.dtype.value != 'f16':
            return fallback
        if node.op == 'constant' and not node.shape:
            continue
        if math.prod(node.shape) != size:
            return fallback
        if node.op in ('add', 'sub', 'mul', 'reshape'):
            todo.extend(node.args)
        elif node.op == 'input':
            reads[node] = node, 0
        elif node.op == 'take' and mask is not None and len(node.args[0].shape) == 1:
            source, index = node.args
            run = _masked_run(index, source.shape[0])
            leaf = _leaf(source)
            if (not run or run[0] is not mask or leaf.op != 'input'
                    or (rows - 1) * width + cols + run[1] > source.shape[0]):
                return fallback
            reads[node] = leaf, run[1]
        else:
            return fallback
    arithmetic = sum(n.op in ('add', 'sub', 'mul') for n in seen)
    if not reads or not arithmetic:
        return fallback
    pre, dense = [], []
    guard = d.emit(pre, 'arm_half_stream_guard', 'bool')
    for leaf in d.kernel.inputs:
        stride = 1
        for axis in reversed(range(len(leaf.shape))):
            if leaf.shape[axis] > 1:
                match = d.binary(pre, 'eq', d.view_stride(leaf, axis, pre), d.const(pre, stride), 'bool')
                guard = d.binary(pre, 'and', guard, match, 'bool')
            stride *= leaf.shape[axis]
    lanes = 2 * d.lanes
    span = min(width, (cols + lanes - 1) // lanes * lanes)
    peel = _peel_tail(cols, span, lanes, len(reads), arithmetic)
    constants = {}

    def splat(n):
        if n not in constants:
            constants[n] = d.emit(dense, 'arm_splat_f16', 'vf16', d.const(dense, n.attr('value'), 'f32'))
        return constants[n]

    def stream(body, base, length, active):
        if not length:
            return
        block, iv = [], d.value('i64')
        x = d.binary(block, 'mul', iv, d.const(block, lanes))
        offset = d.binary(block, 'add', base, x)
        def predicate(end):
            return d.emit(block, 'arm_predicate_halfs', 'vpred16',
                          d.binary(block, 'sub', d.const(block, end), x))
        # A single predicate for every complete vector avoids live mask spills
        # when the backend unrolls small loops.
        pg = (d.emit(dense, 'arm_predicate_halfs', 'vpred16', d.const(dense, lanes))
              if peel and length % lanes == 0 else predicate(length))
        if not active:
            result = splat(fill)
        else:
            valid = pg if active == length else predicate(active)
            cache = {}
            def visit(n):
                if n in cache:
                    return cache[n]
                if n in reads:
                    leaf, delta = reads[n]
                    index = d.binary(block, 'add', offset, d.const(block, delta))
                    byte = d.binary(block, 'mul', index, d.const(block, 2))
                    value = d.emit(block, 'arm_load_f16', 'vf16', valid, byte, input=d.inputs[leaf])
                elif n.op == 'constant':
                    value = splat(n)
                elif n.op == 'reshape':
                    value = visit(n.args[0])
                else:
                    value = d.emit(block, 'arm_' + n.op + '_f16', 'vf16', valid, *map(visit, n.args))
                cache[n] = value
                return value
            result = visit(root)
            if active != length:
                result = d.emit(block, 'arm_select_f16', 'vf16', valid, result, splat(fill))
        block.append(Instruction('arm_store_f16', args=(pg, offset, result), attrs={'output': 0}))
        body.append(Instruction('for', attrs={'iv': iv, 'extent': (length + lanes - 1) // lanes}, body=block))

    line, row = [], d.value('i64')
    start = d.binary(line, 'mul', row, d.const(line, width))
    # No vector starts past the last valid lane of any shifted input.
    full = cols // lanes * lanes if peel else span
    stream(line, start, full, min(cols, full))
    if full < span:
        tail = d.binary(line, 'add', start, d.const(line, full))
        stream(line, tail, span - full, cols - full)
    if span < width:
        stream(line, d.binary(line, 'add', start, d.const(line, span)), width - span, 0)
    dense.append(Instruction('for', attrs={'iv': row, 'extent': rows}, body=line))
    if rows * width < size:
        stream(dense, d.const(dense, rows * width), size - rows * width, 0)
    other = d.emit(pre, 'logical_not', 'bool', guard)
    return pre + [Instruction('if', args=(guard,), body=dense), Instruction('if', args=(other,), body=fallback)]
