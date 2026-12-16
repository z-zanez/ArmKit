"""Overlap completed floating column exports with the next two-tile ZA bank."""
from dataclasses import replace

from .lowering import Instruction as I
from .fp32_stream_policy import permits_wide_bank


def eligible(driver, plan):
    child, product = plan.child, plan.product
    m, n = product.shape
    schedule = child.schedule
    dtype = product.args[0].dtype.value
    bfloat = (dtype == 'bf16' and getattr(driver, 'bf16_column_banks_enabled', False)
              and not getattr(child, 'grouped', False)
              and not getattr(child, 'panel_width', 0) and schedule.packed_layout == 'panel-major')
    return (getattr(driver, 'banked_columns_enabled', False)
            and driver.automatic_blocks
            and driver.target.sve_bits == driver.target.sme_bits == 512
            and (dtype == 'f32' or bfloat)
            and product.args[0].shape[1] == 64
            and m >= 32 and m % 16 == 0
            and (n == 32 or (bfloat and (n == 4 * child.lanes
                             or (getattr(driver, 'wide_bfloat_columns', False)
                                 and n > 4 * child.lanes and n % (2 * child.lanes) == 0
                                 and m >= n)))
                 or (getattr(driver, 'wide_column_banks_enabled', False)
                            and dtype == 'f32' and n > 32 and n % 32 == 0
                            and permits_wide_bank(product, driver.packing_consumers)))
            and not (schedule.cache_block or schedule.panel_rows or schedule.panel_columns
                     or schedule.outline_tiles or schedule.direct_rhs)
            and not getattr(child, 'buffered_rows', False)
            and not getattr(child, 'stream_reductions', ()))


def configure(driver, plan):
    child = plan.child
    child.schedule = replace(child.schedule, tile=(child.lanes, 2 * child.lanes, child.schedule.tile[2]))
    child.banked_column_exports = True
    child.guarded_bf16_extrema = getattr(driver, 'guarded_bf16_extrema', False)
    child.register_column_extrema = (getattr(driver, 'fp32_stream_policy', False)
                                     and plan.product.shape[1] > 2 * child.lanes)
    driver.emitted_block_matrices[plan.product]['tile'] = list(child.schedule.tile)


def lower(l, *, chunks=4, carry_extrema=None):
    if carry_extrema is None:
        carry_extrema = getattr(l, 'register_column_extrema', False)
    bfloat = l.dot.args[0].dtype.value == 'bf16'
    guard = l.column_guard
    if bfloat and guard is not None and getattr(l, 'guarded_bf16_extrema', False):
        slow = _bank_body(l, chunks, False)
        l.column_guard = None
        try:
            fast = _bank_body(l, chunks, True)
        finally:
            l.column_guard = guard
        body = []
        enabled = l.binary(body, 'ne', guard, l.const(body, 0), 'bool')
        fallback = l.emit(body, 'logical_not', 'bool', enabled)
        body.extend((I('if', args=(enabled,), body=fast),
                     I('if', args=(fallback,), body=slow)))
    else:
        body = _bank_body(l, chunks, carry_extrema and guard is None)
    if bfloat:
        setup = l.packing_operands()
        setup += l.packing(len(setup))
    else:
        setup = l.packing()
    return l.make_program(l.prologue + body, setup)


def _bank_body(l, chunks, registers):
    lanes, (m, n) = l.lanes, l.dot.shape
    k = l.dot.args[0].shape[1]
    bfloat = l.dot.args[0].dtype.value == 'bf16'
    if not (k == 64 and m >= 2 * lanes and m % lanes == 0
            and n >= 2 * lanes and n % (2 * lanes) == 0
            and l.schedule.tile[:2] == (lanes, 2 * lanes) and hasattr(l, 'column_specs')):
        raise ValueError('invalid banked column export plan')
    body = []
    if registers:
        l.column_register_state = None
    wide = n > 2 * lanes
    chunks = chunks if wide else 4
    if chunks not in (2,4,8):
        raise ValueError('invalid column export subdivision')
    if wide:
        column_pair = l.value('i64')
        column_base = l.binary(body, 'mul', column_pair, l.const(body, 2 * lanes))
    pg = l.emit(body, 'arm_full_predicate', 'vpred')
    ph = l.emit(body, 'arm_predicate_halfs', 'vpred16', l.const(body, 2 * lanes)) if bfloat else None
    valid = l.const(body, True, 'bool')

    def export(index, bank, start, count, dest):
        rowbase = l.binary(dest, 'mul', index, l.const(dest, lanes))
        rowbase = l.binary(dest, 'add', rowbase, l.const(dest, start))
        col0, col1 = ((column_base, l.binary(dest, 'add', column_base, l.const(dest, lanes)))
                     if wide else (l.const(dest, 0), l.const(dest, lanes)))
        rows, iv = [], l.value('i64')
        row = l.binary(rows, 'add', rowbase, iv)
        previous = l.za_row

        def read(block, predicate, ri, tile, **kwargs):
            physical = l.binary(block, 'add', ri, l.const(block, start))
            return previous(block, predicate, physical, tile, **kwargs)

        l.za_row = read
        try:
            l.output_row(rows, row, iv, [(bank, col0, valid, pg), (bank + 1, col1, valid, pg)])
        finally:
            l.za_row = previous
        if registers:
            from .column_registers import export as register_export
            dest.extend(register_export(l, iv, count, rows))
        else:
            dest.append(l.za_output_loop(iv, count, rows))

    def compute(index, bank, previous, dest):
        row = l.binary(dest, 'mul', index, l.const(dest, lanes))
        # ZA32 tiles 0/1 and 2/3 occupy disjoint physical byte-slice masks.
        dest.append(I('arm_za_zero', attrs={'mask': 0x33 if bank == 0 else 0xcc}))
        extent = k // 2 if bfloat else k
        for part in range(chunks):
            inner, iv = [], l.value('i64')
            kk = l.binary(inner, 'add', iv, l.const(inner, part * (extent // chunks)))
            if bfloat:
                address = l.offset(inner, index, kk, l.const(inner, 0), l.const(inner, 0), 0, local=True)
                left = l.emit(inner, 'arm_load_bf16', 'vbf16', ph, address)
            else:
                left = l.load_view(l.dot.args[0], (row, kk), 0, pg, inner)
            for column in range(2):
                if bfloat:
                    panel = l.const(inner, column)
                    if wide:
                        panel = l.binary(inner, 'add', l.binary(inner, 'mul', column_pair, l.const(inner, 2)), panel)
                    address = l.offset(inner, panel, kk,
                                       l.const(inner, 0), l.const(inner, 0), l.b_base, local=True)
                    right = l.emit(inner, 'arm_load_bf16', 'vbf16', ph, address)
                    inner.append(I('arm_mopa_bf16', args=(ph, ph, left, right), attrs={'tile': bank + column}))
                else:
                    col = l.const(inner, column * lanes)
                    if wide:
                        col = l.binary(inner, 'add', col, column_base)
                    right = l.load_view(l.dot.args[1], (kk, col), 1, pg, inner)
                    inner.append(I('arm_mopa', args=(pg, pg, left, right), attrs={'tile': bank + column}))
            # Carried extrema extend vector lifetimes. Keeping the inner K
            # loop compact also avoids hoisting many temporary addresses into
            # scalar spills around the interleaved export groups.
            dest.append(I('for', attrs={'iv': iv, 'extent': extent // chunks,
                                       'unroll': not registers}, body=inner))
            if previous is not None:
                export(previous, 2 - bank, part * (lanes // chunks), lanes // chunks, dest)

    total = m // lanes
    compute(l.const(body, 0), 0, None, body)
    if registers:
        # Seed one completed row tile, then carry its extrema through pairs
        # of ZA banks. Only the final state is written to reduction scratch.
        compute(l.const(body, 1), 2, l.const(body, 0), body)
        initial = l.column_register_state
        pair, inner = l.value('i64'), []
        accs = tuple(l.value('vf32') for _ in initial)
        results = tuple(l.value('vf32') for _ in initial)
        l.column_register_state = accs
        even = l.binary(inner, 'add', l.binary(inner, 'mul', pair, l.const(inner, 2)), l.const(inner, 2))
        previous = l.binary(inner, 'sub', even, l.const(inner, 1))
        odd = l.binary(inner, 'add', even, l.const(inner, 1))
        compute(even, 0, previous, inner)
        compute(odd, 2, even, inner)
        body.append(I('reduce_group', args=l.column_register_state, attrs={
            'iv': pair, 'extent': (total - 2) // 2, 'unroll': False,
            'accs': accs, 'results': results, 'initials': initial,
            ('bf16_register_extrema' if bfloat else 'column_register_extrema'): True}, body=inner))
        l.column_register_state = results
        if total % 2:
            compute(l.const(body, total - 1), 0, l.const(body, total - 2), body)
            export(l.const(body, total - 1), 0, 0, lanes, body)
        else:
            export(l.const(body, total - 1), 2, 0, lanes, body)
        from .column_registers import finish
        finish(l, body)
        if wide:
            body = [I('for', attrs={'iv': column_pair, 'extent': n // (2 * lanes),
                                   'wide_column_banks': True}, body=body)]
        return body
    pair, inner = l.value('i64'), []
    even = l.binary(inner, 'mul', pair, l.const(inner, 2))
    odd = l.binary(inner, 'add', even, l.const(inner, 1))
    following = l.binary(inner, 'add', even, l.const(inner, 2))
    compute(odd, 2, even, inner)
    compute(following, 0, odd, inner)
    attrs = {'iv': pair, 'extent': (total - 1) // 2, 'unroll': False, 'column_banks': 2}
    if bfloat:
        attrs['bf16_column_banks'] = True
    body.append(I('for', attrs=attrs, body=inner))
    if total % 2 == 0:
        compute(l.const(body, total - 1), 2, l.const(body, total - 2), body)
        export(l.const(body, total - 1), 2, 0, lanes, body)
    else:
        export(l.const(body, total - 1), 0, 0, lanes, body)
    if wide:
        body = [I('for', attrs={'iv': column_pair, 'extent': n // (2 * lanes),
                               'wide_column_banks': True}, body=body)]
    return body
