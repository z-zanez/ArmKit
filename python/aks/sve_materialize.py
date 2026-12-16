"""Cache-blocked, bit-preserving materialization of two-dimensional views."""
from .lowering import Instruction
from .packing_tiles import cache_tiles


def lower_transpose(lowerer):
    node = lowerer.output
    if (node.op != 'transpose' or len(node.shape) != 2 or node.dtype.value != 'f32'
            or lowerer.schedule.output_layout != 'contiguous'
            or lowerer.schedule.streaming_packing
            or any(value.op not in {'input', 'transpose'} for value in lowerer.kernel.nodes)):
        return None
    m, n = node.shape
    if not m or not n:
        return lowerer.make_program([], workspace_bytes=0)
    leaf, _ = lowerer.view(node)
    body = []
    row_stride = lowerer.view_stride(node, 0, body)
    col_stride = lowerer.view_stride(node, 1, body)
    one = lowerer.const(body, 1)
    forward = lowerer.binary(body, 'eq', row_stride, one, 'bool')
    reverse = lowerer.binary(body, 'eq', row_stride, lowerer.const(body, -1), 'bool')
    contiguous = lowerer.binary(body, 'eq', col_stride, one, 'bool')

    def position(target, row, col):
        return lowerer.binary(target, 'add', lowerer.binary(target, 'mul', row,
                              lowerer.const(target, n)), col)

    def store(target, row, col, value, vector=False):
        target.append(Instruction('store4' if vector else 'store',
            args=(position(target, row, col), value), attrs={'output': 0}))

    def tile(target, starts, extents, mode):
        full = lowerer.binary(target, 'eq', extents[0], lowerer.const(target, 4), 'bool')
        full = lowerer.binary(target, 'and', full,
            lowerer.binary(target, 'eq', extents[1], lowerer.const(target, 4), 'bool'), 'bool')
        fast, slow = [], []
        if mode != 'scalar':
            vectors = []
            for lane in range(4):
                row, col = starts[0], starts[1]
                if mode == 'copy':
                    row = lowerer.binary(fast, 'add', row, lowerer.const(fast, lane))
                else:
                    col = lowerer.binary(fast, 'add', col, lowerer.const(fast, lane))
                    if mode == 'reverse':
                        row = lowerer.binary(fast, 'add', row, lowerer.const(fast, 3))
                offset = lowerer.view_offset(node, (row, col), fast)
                vectors.append(lowerer.emit(fast, 'pack_load4', 'v4f32', offset,
                                            input=lowerer.inputs[leaf]))
            if mode != 'copy':
                def shuffle(a, b, mask):
                    return lowerer.emit(fast, 'shuffle4', 'v4f32', a, b, mask=mask)
                t0 = shuffle(vectors[0], vectors[1], (0, 4, 1, 5))
                t1 = shuffle(vectors[0], vectors[1], (2, 6, 3, 7))
                t2 = shuffle(vectors[2], vectors[3], (0, 4, 1, 5))
                t3 = shuffle(vectors[2], vectors[3], (2, 6, 3, 7))
                vectors = [shuffle(t0, t2, (0, 1, 4, 5)), shuffle(t0, t2, (2, 3, 6, 7)),
                           shuffle(t1, t3, (0, 1, 4, 5)), shuffle(t1, t3, (2, 3, 6, 7))]
                if mode == 'reverse':
                    vectors.reverse()
            for lane, value in enumerate(vectors):
                row = lowerer.binary(fast, 'add', starts[0], lowerer.const(fast, lane))
                store(fast, row, starts[1], value, vector=True)
        ri, ci = lowerer.value('i64'), lowerer.value('i64')
        rows, columns = [], []
        row = lowerer.binary(rows, 'add', starts[0], ri)
        col = lowerer.binary(columns, 'add', starts[1], ci)
        value = lowerer.expression(node, (row, col), columns, {})
        store(columns, row, col, value)
        rows.append(Instruction('for', attrs={'iv': ci, 'extent': extents[1]}, body=columns))
        slow.append(Instruction('for', attrs={'iv': ri, 'extent': extents[0]}, body=rows))
        if mode == 'scalar':
            target.extend(slow)
        else:
            target.append(Instruction('if', args=(full,), body=fast))
            partial = lowerer.emit(target, 'logical_not', 'bool', full)
            target.append(Instruction('if', args=(partial,), body=slow))

    # Dispatch on descriptors once; each tile writes directly to final storage.
    transposed = lowerer.binary(body, 'logical_or', forward, reverse, 'bool')
    ordinary = lowerer.emit(body, 'logical_not', 'bool', transposed)
    copy = lowerer.binary(body, 'and', ordinary, contiguous, 'bool')
    neither = lowerer.emit(body, 'logical_not', 'bool', contiguous)
    scalar = lowerer.binary(body, 'and', ordinary, neither, 'bool')
    for guard, mode in ((forward, 'transpose'), (reverse, 'reverse'), (copy, 'copy'), (scalar, 'scalar')):
        nested = []
        cache_tiles(lowerer, node.shape, (1, 0), nested,
                    lambda dst, starts, extents: tile(dst, starts, extents, mode))
        body.append(Instruction('if', args=(guard,), body=nested))
    return lowerer.make_program(body, workspace_bytes=0)
