"""Group four reduction coordinates into each lane of an SVE byte dot."""

from .access_analysis import AccessAnalysis
from .guarded_program import guarded_program
from .lowering import Instruction


def operands(kernel):
    if len(kernel.outputs) != 1:
        return None
    root = kernel.outputs[0]
    if root.op != 'sum' or root.dtype.value != 'i32':
        return None
    product = root.args[0]
    if product.op != 'mul' or product.dtype.value != 'i32' or len(product.shape) != 2:
        return None
    for node in kernel.nodes:
        if node is product or node is root:
            continue
        if node.op == 'cast' and node.dtype.value == 'i32':
            continue
        if node.op not in {'input', 'transpose', 'reshape', 'broadcast_to', 'index'}:
            return None
    reads = AccessAnalysis().reads(product)
    if reads is None or len(reads) != 2:
        return None
    axis = root.attr('axis')
    width, length = product.shape[1-axis], product.shape[axis]
    matrix = vector = None
    for read in reads:
        leaf = read.view.leaf
        independent, contracted = read.axes[1-axis], read.axes[axis]
        if (leaf.dtype.value not in {'i8', 'u8'} or any(read.view.origin)
                or contracted.multiplier != 1 or contracted.input_axis is None
                or leaf.shape[contracted.input_axis] != length):
            return None
        if independent.constant:
            vector = leaf, contracted.input_axis
        elif (independent.multiplier == 1 and independent.input_axis != contracted.input_axis
              and leaf.shape[independent.input_axis] == width):
            matrix = leaf, independent.input_axis, contracted.input_axis
    if matrix is None or vector is None or matrix[0].dtype != vector[0].dtype:
        return None
    return matrix, vector, width, length


def guarded(driver, fallback):
    if (driver.schedule.output_layout != 'contiguous'
            or not driver.target.triple.startswith('aarch64-')):
        return None
    match = operands(driver.kernel)
    if match is None:
        return None
    (matrix, output_axis, reduction_axis), (vector, factor_axis), width, length = match
    if width < driver.lanes or length < 4:
        return None
    d = type(driver)(driver.kernel, driver.schedule, driver.target)
    d.counter = driver.counter
    guard = []
    unit = d.const(guard, 1)
    def unit_stride(leaf, axis):
        stride = d.emit(guard, 'stride', 'i64', slot=d.strides[leaf] + axis)
        return d.binary(guard, 'eq', stride, unit, 'bool')
    ready = d.binary(guard, 'and', unit_stride(matrix, output_axis),
                     unit_stride(vector, factor_axis), 'bool')
    other = d.emit(guard, 'logical_not', 'bool', ready)
    body = []
    stride = d.emit(body, 'stride', 'i64', slot=d.strides[matrix] + reduction_axis)
    zero = d.emit(body, 'arm_splat_i32', 'vi32', d.const(body, 0, 'i32'))
    vector_bytes = 4 * d.lanes
    # Eight INT32 accumulators cover two input vectors and share one factor
    # load. Interleave four rows at a time to bound live byte temporaries.
    block = 2 * vector_bytes

    def tile(code, first, live):
        groups = (live + d.lanes - 1) // d.lanes
        fragments = []
        for start in range(0, live, vector_bytes):
            count = min(vector_bytes, live - start)
            pg = d.emit(code, 'arm_predicate_bytes', 'vpred8', d.const(code, count))
            fragments.append((start, (count + d.lanes - 1) // d.lanes, pg))

        def accumulate(part, k, count, accs):
            word = d.emit(part, 'arm_load_partial_word', 'i32', k, input=d.inputs[vector], bytes=count)
            factor = d.emit(part, 'arm_splat_i32', 'vi32', word)
            start = d.binary(part, 'add', d.binary(part, 'mul', k, stride), first)
            updates = []
            for delta, parts, pg in fragments:
                offset = d.binary(part, 'add', start, d.const(part, delta)) if delta else start
                rows = []
                for term in range(count):
                    if term:
                        offset = d.binary(part, 'add', offset, stride)
                    rows.append(d.emit(part, 'arm_byte_words', 'vi32', pg, offset, input=d.inputs[matrix]))
                rows.extend([zero] * (4 - count))
                for pair in range((parts + 1) // 2):
                    left = d.emit(part, 'arm_zip_bytes', 'vi32', rows[0], rows[1], half=pair)
                    right = d.emit(part, 'arm_zip_bytes', 'vi32', rows[2], rows[3], half=pair)
                    for half in range(min(2, parts - 2 * pair)):
                        packed = d.emit(part, 'arm_zip_halfs', 'vi32', left, right, half=half)
                        updates.append(d.emit(part, 'arm_byte_dot', 'vi32', accs[len(updates)], packed,
                                              factor, signed=matrix.dtype.value == 'i8'))
            return tuple(updates)
        step = []
        iv = d.value('i64')
        k = d.binary(step, 'mul', iv, d.const(step, 4))
        accs = tuple(d.value('vi32') for _ in range(groups))
        finals = tuple(d.value('vi32') for _ in range(groups))
        code.append(Instruction('reduce_group', args=accumulate(step, k, 4, accs), attrs={
            'iv': iv, 'extent': length // 4, 'initials': (zero,) * groups,
            'accs': accs, 'results': finals}, body=step))
        if length % 4:
            finals = accumulate(code, d.const(code, length // 4 * 4), length % 4, finals)
        for i, value in enumerate(finals):
            active = min(d.lanes, live - i * d.lanes)
            mask = d.emit(code, 'arm_predicate', 'vpred', d.const(code, active))
            dest = d.binary(code, 'add', first, d.const(code, i * d.lanes))
            code.append(Instruction('arm_store_i32', args=(mask, dest, value), attrs={'output': 0}))

    if width >= block:
        blocks, iv = [], d.value('i64')
        tile(blocks, d.binary(blocks, 'mul', iv, d.const(blocks, block)), block)
        body.append(Instruction('for', attrs={'iv': iv, 'extent': width // block}, body=blocks))
    if width % block:
        tile(body, d.const(body, width // block * block), width % block)
    d.workspace_buffers.clear()
    alternate = d.make_program(body, workspace_bytes=0)
    driver.counter = d.counter
    return guarded_program(fallback, alternate, guard, ready, other)
