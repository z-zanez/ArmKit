"""Two-dimensional FP32 ZA grids with shared row and column operands."""

from .lowering import Instruction


def ordered_unroll(l, body, k, load, compute):
    """Expose bounded independent loads while preserving each ZA tile's K order."""
    factor, ahead = l.schedule.reduction_unroll, l.schedule.load_ahead
    chunks, remainder = divmod(k, factor)
    if chunks:
        inner, iv = [], l.value('i64')
        base = l.binary(inner, 'mul', iv, l.const(inner, factor))
        pending = {}
        for step in range(factor):
            pending[step] = load(inner, l.binary(inner, 'add', base, l.const(inner, step)))
            if step >= ahead:
                compute(inner, pending.pop(step - ahead))
        for operands in pending.values():
            compute(inner, operands)
        body.append(Instruction('for', attrs={'iv': iv, 'extent': chunks}, body=inner))
    for step in range(remainder):
        compute(body, load(body, l.const(body, chunks * factor + step)))


def layout_versions(l, body, emit):
    """Select operand layouts before entering an ordered reduction loop."""
    def visit(destination, axis, layouts):
        if axis == 2:
            emit(destination, layouts)
            return
        node = l.dot.args[axis]
        if node in l.computed_operands or l.rhs_panel(node, axis):
            visit(destination, axis + 1, (*layouts, False))
        elif node.shape[axis] == 1:
            visit(destination, axis + 1, (*layouts, True))
        else:
            direct = l.direct_view(node, axis, destination)
            packed = l.binary(destination, 'eq', direct, l.const(destination, False, 'bool'), 'bool')
            for flag, condition in ((True, direct), (False, packed)):
                branch = []
                visit(branch, axis + 1, (*layouts, flag))
                destination.append(Instruction('if', args=(condition,), body=branch))
    visit(body, 0, ())


def legacy_grid_program(kernel, schedule, target):
    """Reconstruct pre-column-export grids for exact saved-source validation."""
    from .arm import SMELowerer
    if (schedule.matrix_engine != 'sme' or schedule.output_layout != 'strided'
            or len(kernel.outputs) != 1
            or any(node.op in ('sum', 'max', 'min', 'batched_matmul', 'block_scaled_matmul')
                   for node in kernel.nodes)):
        return None
    products = [node for node in kernel.nodes if node.op == 'matmul']
    if len(products) != 1 or products[0].args[0].dtype.value != 'f32':
        return None
    lowerer = SMELowerer(kernel, schedule, target)
    if (schedule.tile[0] == lowerer.lanes and schedule.reduction_unroll == 1
            and not schedule.k_pipeline):
        return None
    return lower_grid(lowerer, column_exports=False)


def lower_grid(l, *, column_exports=True):
    m, n = l.dot.shape
    if not m or not n:
        return l.make_program([], workspace_bytes=0)
    k = l.dot.args[0].shape[1]
    bm, bn, bk = l.schedule.tile
    mr, nr = bm // l.lanes, bn // l.lanes
    rows, columns = [], []
    im, jn = l.value('i64'), l.value('i64')
    mi = l.binary(rows, 'mul', im, l.const(rows, bm))
    nj = l.binary(columns, 'mul', jn, l.const(columns, bn))

    def locations(body, origin, extent, count):
        result = []
        for index in range(count):
            start = l.binary(body, 'add', origin, l.const(body, index * l.lanes))
            valid = l.binary(body, 'lt', start, l.const(body, extent), 'bool')
            remaining = l.binary(body, 'sub', l.const(body, extent), start)
            length = l.minimum(body, l.const(body, l.lanes), remaining)
            length = l.emit(body, 'select', 'i64', valid, length, l.const(body, 0))
            predicate = l.emit(body, 'arm_predicate', 'vpred', length)
            # Empty edge tiles must not form out-of-object source pointers.
            safe = l.emit(body, 'select', 'i64', valid, start, l.const(body, 0))
            result.append((start, safe, length, predicate, valid))
        return result

    row_tiles = locations(rows, mi, m, mr)
    column_tiles = locations(columns, nj, n, nr)
    columns.append(Instruction('arm_za_zero'))
    groups, inner = [], []
    kg, ki = l.value('i64'), l.value('i64')
    k0 = l.binary(groups, 'mul', kg, l.const(groups, bk))
    extent = l.minimum(groups, l.const(groups, bk), l.binary(groups, 'sub', l.const(groups, k), k0))
    kk = l.binary(inner, 'add', k0, ki)
    def load(body, kk, layouts=(None, None)):
        av = [l.load_view(l.dot.args[0], (safe, kk), 0, pg, body, direct_access=layouts[0])
              for _, safe, _, pg, _ in row_tiles]
        bv = [l.load_view(l.dot.args[1], (kk, safe), 1, pg, body, direct_access=layouts[1])
              for _, safe, _, pg, _ in column_tiles]
        return av, bv

    def compute(body, operands):
        av, bv = operands
        for r, (_, _, _, pm, _) in enumerate(row_tiles):
            for c, (_, _, _, pn, _) in enumerate(column_tiles):
                body.append(Instruction('arm_mopa', args=(pm, pn, av[r], bv[c]), attrs={'tile': r * nr + c}))

    if l.schedule.k_pipeline:
        from .sme_k_pipeline import pipeline
        if k:
            layout_versions(l, columns, lambda body, layouts: pipeline(
                l, body, lambda destination, kk: load(destination, kk, layouts),
                compute, 'vf32', mr, nr, groups=k))
    elif l.schedule.reduction_unroll != 1:
        if k:
            layout_versions(l, columns, lambda body, layouts: ordered_unroll(
                l, body, k, lambda destination, kk: load(destination, kk, layouts), compute))
    else:
        compute(inner, load(inner, kk))
        groups.append(Instruction('for', attrs={'iv': ki, 'extent': extent}, body=inner))
        columns.append(Instruction('for', attrs={'iv': kg, 'extent': (k + bk - 1) // bk}, body=groups))
    ordinary_output = []
    for r, (start, _, length, _, _) in enumerate(() if l.export_transposed else row_tiles):
        result_rows, ri = [], l.value('i64')
        row = l.binary(result_rows, 'add', start, ri)
        l.output_row(result_rows, row, ri, [
            (r * nr + c, col, valid, pn)
            for c, (col, _, _, pn, valid) in enumerate(column_tiles)])
        ordinary_output.append(l.za_output_loop(ri, length, result_rows))
    guards = l.column_output_guards() if column_exports and not l.export_transposed else None
    if guards is None and not l.export_transposed:
        columns.extend(ordinary_output)
    else:
        column_output = []
        for r, (start, _, _, pm, valid) in enumerate(row_tiles):
            tile_output = []
            l.output_columns(tile_output, start, pm, [
                (r * nr + c, col, col_valid, pn)
                for c, (col, _, _, pn, col_valid) in enumerate(column_tiles)])
            # An empty row tile must not form epilogue or output addresses.
            column_output.append(Instruction('if', args=(valid,), body=tile_output))
        if l.export_transposed:
            columns.extend(column_output)
        else:
            vertical, horizontal = guards
            columns.extend((Instruction('if', args=(vertical,), body=column_output),
                            Instruction('if', args=(horizontal,), body=ordinary_output)))
    rows, columns = l.outline_output_tile(rows, columns, im, jn)
    if l.schedule.tile_group:
        body = l.grouped_output_loops(rows, columns, im, jn, m, n)
    elif l.schedule.tile_order == 'column-major':
        rows.extend(columns)
        body = [Instruction('for', attrs={'iv': jn, 'extent': (n + bn - 1) // bn},
                            body=[Instruction('for', attrs={'iv': im, 'extent': (m + bm - 1) // bm}, body=rows)])]
    else:
        rows.append(Instruction('for', attrs={'iv': jn, 'extent': (n + bn - 1) // bn}, body=columns))
        body = [Instruction('for', attrs={'iv': im, 'extent': (m + bm - 1) // bm}, body=rows)]
    return l.make_program(l.prologue + body, l.packing())
