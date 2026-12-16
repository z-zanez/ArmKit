"""Cache-panel traversal with ordered, bit-preserving ZA continuation.

Inputs are packed once in K-slab order. One M/N macro tile of accumulator
scratch is reused; no partial sums are added together and epilogues run once.
"""

from .lowering import Instruction


def lower_cache_block(l):
    bm, bn, _ = l.schedule.tile
    mc, nc, kc = l.schedule.cache_block
    mr, nr = bm // l.lanes, bn // l.lanes
    panels = max(1, (l.k + kc - 1) // kc)
    scratch = (l.workspace_floats * 4 + 63) // 64 * 64
    if panels > 1:
        l.record_workspace(scratch, mc * nc * 4, pinned=True)
        l.workspace_floats = scratch // 4 + mc * nc
    integer = not l.half
    suffix = '_i32' if integer else ''
    vector = 'vi32' if integer else 'vf32'
    pred_op, pred_ty = ('arm_predicate_halfs', 'vpred16') if l.half else ('arm_predicate_bytes', 'vpred8')
    load_op, load_ty = {'i8': ('arm_load_i8', 'vi8'), 'f16': ('arm_load_f16', 'vf16'),
                        'bf16': ('arm_load_bf16', 'vbf16')}[l.input_dtype]
    outer, macro_cols, phases, rows, columns = [], [], [], [], []
    um, un, pk, im, jn = (l.value('i64') for _ in range(5))

    def add(b, a, c): return l.binary(b, 'add', a, c)
    def mul(b, a, c): return l.binary(b, 'mul', a, l.const(b, c))
    def sub(b, a, c): return l.binary(b, 'sub', a, c)
    def loop(iv, extent, body): return Instruction('for', attrs={'iv': iv, 'extent': extent}, body=body)

    mi = mul(outer, um, mc)
    nj = mul(macro_cols, un, nc)
    mtiles = l.minimum(outer, l.const(outer, mc // bm),
        l.binary(outer, 'idiv', add(outer, sub(outer, l.const(outer, l.m), mi), l.const(outer, bm - 1)), l.const(outer, bm)))
    ntiles = l.minimum(macro_cols, l.const(macro_cols, nc // bn),
        l.binary(macro_cols, 'idiv', add(macro_cols, sub(macro_cols, l.const(macro_cols, l.n), nj), l.const(macro_cols, bn - 1)), l.const(macro_cols, bn)))
    first = mul(phases, pk, kc // l.group_width)
    count = l.minimum(phases, l.const(phases, kc // l.group_width), sub(phases, l.const(phases, l.groups), first))
    last = l.binary(phases, 'eq', pk, l.const(phases, panels - 1), 'bool')
    continuing = l.binary(phases, 'gt', pk, l.const(phases, 0), 'bool')
    pending = l.binary(phases, 'eq', last, l.const(phases, False, 'bool'), 'bool')

    def axis(body, start, extent, tiles):
        result = []
        for i in range(tiles):
            pos = add(body, start, l.const(body, i * l.lanes))
            valid = l.binary(body, 'lt', pos, l.const(body, extent), 'bool')
            active = l.minimum(body, l.const(body, l.lanes), sub(body, l.const(body, extent), pos))
            active = l.emit(body, 'select', 'i64', valid, active, l.const(body, 0))
            predicate = l.emit(body, pred_op, pred_ty, mul(body, active, l.group_width))
            panel = l.binary(body, 'idiv', pos, l.const(body, l.lanes))
            panel = l.emit(body, 'select', 'i64', valid, panel, l.const(body, 0))
            result.append((pos, active, predicate, panel, valid))
        return result

    a_tiles = axis(rows, add(rows, mi, mul(rows, im, bm)), l.m, mr)
    b_tiles = axis(columns, add(columns, nj, mul(columns, jn, bn)), l.n, nr)
    words = [l.word_predicate(columns, t[2]) for t in b_tiles]
    columns.append(Instruction('arm_za_zero'))

    def accumulator_rows(restore):
        result = []
        for r, (start, active, _, _, _) in enumerate(a_tiles):
            body, ri = [], l.value('i64')
            row = add(body, start, ri)
            for c, (col, _, _, _, valid) in enumerate(b_tiles):
                block = []
                tile = r * nr + c
                if panels > 1:
                    local = add(block, mul(block, sub(block, row, mi), nc), sub(block, col, nj))
                    position = add(block, l.workspace_base(block, scratch, unit=4), local)
                if restore:
                    value = l.emit(block, 'arm_workspace_load' + suffix, vector, words[c], position, splat=False)
                    block.append(Instruction('arm_za_write' + suffix, args=(words[c], ri, value), attrs={'tile': tile}))
                else:
                    value = l.za_row(block, words[c], ri, tile, integer=integer)
                    if panels > 1:
                        block.append(Instruction('if', args=(pending,), body=[Instruction('arm_workspace_store' + suffix,
                            args=(words[c], position, value))]))
                    final = []
                    if l.converted is not None:
                        floating = value if l.half else l.emit(final, 'arm_i32_to_f32', 'vf32', words[c], value)
                        value = l.epilogue(l.output, row, col, words[c], floating, final, {l.converted: floating})
                    offset = add(final, mul(final, row, l.n), col)
                    final.append(Instruction('arm_store' if l.converted is not None else 'arm_store_i32',
                                             args=(words[c], offset, value), attrs={'output': 0}))
                    block.append(Instruction('if', args=(last,), body=final))
                body.append(Instruction('if', args=(valid,), body=block))
            result.append(l.za_output_loop(ri, active, body))
        return result

    if panels > 1:
        columns.append(Instruction('if', args=(continuing,), body=accumulator_rows(True)))
    def load_group(block, group):
        operands = []
        for tiles, base in ((a_tiles, 0), (b_tiles, l.b_base)):
            values = []
            for _, _, predicate, panel, _ in tiles:
                offset = l.offset(block, panel, group, l.const(block, 0), l.const(block, 0), base,
                                  slab=(first, count))
                values.append(l.emit(block, load_op, load_ty, predicate, offset))
            operands.append(values)
        return operands

    def compute_group(block, operands):
        for r, av in enumerate(operands[0]):
            for c, bv in enumerate(operands[1]):
                block.append(Instruction('arm_mopa_' + l.input_dtype,
                    args=(a_tiles[r][2], b_tiles[c][2], av, bv), attrs={'tile': r * nr + c}))

    reduction, ki = [], l.value('i64')
    unroll = l.schedule.reduction_unroll
    if l.schedule.k_pipeline:
        from .sme_k_pipeline import pipeline

        def carried(block, groups):
            pipeline(l, block, lambda b, g: load_group(b, add(b, first, g)),
                     compute_group, load_ty, mr, nr, groups=groups)

        full_groups = min(l.groups, kc // l.group_width)
        tail_groups = l.groups % (kc // l.group_width)
        if panels == 1 or not tail_groups:
            carried(columns, full_groups)
        else:
            full, tail = [], []
            carried(full, full_groups)
            carried(tail, tail_groups)
            columns.append(Instruction('if', args=(pending,), body=full))
            columns.append(Instruction('if', args=(last,), body=tail))
    elif unroll == 1:
        compute_group(reduction, load_group(reduction, add(reduction, first, ki)))
        columns.append(loop(ki, count, reduction))
    else:
        # Stay inside each K slab; the final partial chunk never speculates loads.
        chunks = l.binary(columns, 'idiv', count, l.const(columns, unroll))
        base = add(reduction, first, mul(reduction, ki, unroll))
        pending_operands = []
        for step in range(unroll):
            pending_operands.append(load_group(reduction, add(reduction, base, l.const(reduction, step))))
            if step >= l.schedule.load_ahead:
                compute_group(reduction, pending_operands.pop(0))
        for operands in pending_operands:
            compute_group(reduction, operands)
        columns.append(loop(ki, chunks, reduction))
        complete = mul(columns, chunks, unroll)
        tail, ti = [], l.value('i64')
        compute_group(tail, load_group(tail, add(tail, first, add(tail, complete, ti))))
        columns.append(loop(ti, sub(columns, count, complete), tail))
    columns.extend(accumulator_rows(False))
    if l.schedule.tile_order == 'column-major':
        phases.append(loop(jn, ntiles, [loop(im, mtiles, rows + columns)]))
    else:
        phases.append(loop(im, mtiles, rows + [loop(jn, ntiles, columns)]))
    macro_cols.append(loop(pk, panels, phases))
    outer.append(loop(un, (l.n + nc - 1) // nc, macro_cols))
    body = [loop(um, (l.m + mc - 1) // mc, outer)]
    setup = l.packing_operands()
    setup += l.packing(len(setup))
    return l.make_program(l.prologue + body, setup)
