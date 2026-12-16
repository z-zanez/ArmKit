"""Reuse identical affine source vectors across adjacent output rows."""
import math
from .access_analysis import AccessAnalysis
from .lowering import Instruction


def cache_resident(kernel, target):
    from .cache_locality import private_l2_bytes
    capacity = private_l2_bytes(target)
    sizes = {'i8': 1, 'u8': 1, 'f16': 2, 'bf16': 2, 'f32': 4, 'i32': 4, 'f64': 8}
    footprint = sum(math.prod(node.shape) * sizes[node.dtype.value]
                    for node in (*kernel.inputs, *kernel.outputs))
    return capacity is not None and 0 < footprint <= capacity


def row_reuse(kernel, rows=2):
    if len(kernel.outputs) != 1 or rows not in (2, 4):
        return None
    shape = kernel.outputs[0].shape
    if (kernel.outputs[0].dtype.value != 'f32' or
            len(shape) < 2 or shape[-2] < rows or shape[-1] < 16):
        return None
    reads = AccessAnalysis().reads(kernel.outputs[0])
    if not reads:
        return None
    views = {}
    for read in reads:
        if not read.node.shape:
            continue
        view = read.view
        if (read.node.shape != shape or len(view.leaf.shape) != len(shape)
                or any(a.input_axis != i or a.multiplier != 1 for i, a in enumerate(view.axes))):
            return None
        views[read.node] = view
    keys = {(view.leaf, view.origin) for view in views.values()}
    expanded = set()
    for source, origin in keys:
        for row in range(rows):
            moved = list(origin)
            moved[-2] += row
            expanded.add((source, tuple(moved)))
    # Dense overlapping floating-point neighborhoods amortize the additional
    # output streams. Sparse or integer stencils retain ordinary row traversal.
    if 3 * (rows * len(keys) - len(expanded)) < rows * len(keys) or len(expanded) > 20:
        return None
    return views


def output(lowerer, node, output_id, views):
    from .sve_reduction import _OUTPUT_STORES
    shape = node.shape
    block_rows, width, _ = lowerer.schedule.tile
    planes, row_groups, columns = [], [], []
    plane, group, col_group = (lowerer.value('i64') for _ in range(3))
    prefix = lowerer.unravel(shape[:-2], plane, planes)
    first_row = lowerer.binary(row_groups, 'mul', group, lowerer.const(row_groups, block_rows))
    start = lowerer.binary(columns, 'mul', col_group, lowerer.const(columns, width))

    def vectors(body, row_start, count):
        full = shape[-1] % width == 0
        stores = []
        full_predicate = lowerer.emit(body, 'arm_full_predicate', 'vpred') if full else None
        for offset in range(0, width, lowerer.lanes):
            part = []
            col = lowerer.binary(body, 'add', start, lowerer.const(body, offset))
            valid = None if full else lowerer.binary(body, 'lt', col, lowerer.const(body, shape[-1]), 'bool')
            pg = full_predicate if full else lowerer.emit(part, 'arm_predicate', 'vpred',
                lowerer.binary(part, 'sub', lowerer.const(part, shape[-1]), col))
            lowerer.reused_reads = {}
            lowerer.reuse_views = views
            for lane in range(count):
                lowerer.reuse_row = lane
                row = lowerer.binary(part, 'add', row_start, lowerer.const(part, lane))
                indices = (*prefix, row, col)
                value = lowerer.vector_expression(node, indices, len(shape)-1, pg, part, {})
                address = lowerer.linear_offset(shape, indices, part)
                store = Instruction(_OUTPUT_STORES[node.dtype.value], args=(pg, address, value),
                                    attrs={'output': output_id})
                if full:
                    stores.append((lane, offset, store))
                else:
                    part.append(store)
            lowerer.reuse_views = {}
            if full:
                body.extend(part)
            else:
                body.append(Instruction('if', args=(valid,), body=part))
        # Retire adjacent output vectors together to keep each write stream
        # contiguous even when inputs were evaluated across several rows.
        body.extend(store for _, _, store in sorted(stores, key=lambda item: item[:2]))

    vectors(columns, first_row, block_rows)
    row_groups.append(Instruction('for', attrs={'iv': col_group, 'extent': math.ceil(shape[-1]/width)}, body=columns))
    planes.append(Instruction('for', attrs={'iv': group, 'extent': shape[-2]//block_rows}, body=row_groups))
    remainder = shape[-2] % block_rows
    if remainder:
        col_group = lowerer.value('i64')
        tail = []
        start = lowerer.binary(tail, 'mul', col_group, lowerer.const(tail, width))
        first = lowerer.const(tail, shape[-2] - remainder)
        vectors(tail, first, remainder)
        planes.append(Instruction('for', attrs={'iv': col_group, 'extent': math.ceil(shape[-1]/width)}, body=tail))
    return [Instruction('for', attrs={'iv': plane, 'extent': math.prod(shape[:-2])}, body=planes)]
