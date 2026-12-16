"""Share B vectors between ZA tiles and a short SVE row remainder.

The dataflow follows KirbyMM's concurrent SME/SVE edge-row strategy. Selection
uses a register budget and a bounded small-matrix domain, never measured shapes.
"""
from dataclasses import replace

from .lowering import Instruction


def eligible(kernel, schedule, target):
    if (schedule.matrix_engine != 'sme' or schedule.threads != 1
            or schedule.math_mode != 'strict' or target.sve_bits != 512
            or target.sme_bits != 512 or len(kernel.outputs) != 1
            or schedule.tile_group or schedule.cache_block or schedule.k_pipeline
            or schedule.reduction_unroll != 1 or schedule.outline_tiles
            or schedule.panel_rows or schedule.panel_columns or schedule.direct_rhs):
        return False
    products = [node for node in kernel.nodes if node.op == 'matmul']
    if len(products) != 1:
        return False
    product = products[0]
    if (product.args[0].dtype.value != 'f32' or len(product.shape) != 2
            or kernel.outputs != (product,)
            or any(node.op not in {'input', 'transpose', 'index', 'matmul'} for node in kernel.nodes)):
        return False
    m, n = product.shape
    k = product.args[0].shape[1]
    if any(type(v) is not int for v in (m, n, k)) or not (1 <= n <= 128 and 1 <= k <= 512):
        return False
    rows, tail = divmod(m, 16)
    if not (1 <= rows <= 4 and 1 <= tail <= 4):
        return False
    columns = min(4 // rows, (n + 15) // 16)
    return rows + columns + tail + tail * columns <= 28


def select_schedule(kernel, schedule, *, compiler, target, backend):
    if not eligible(kernel, schedule, target):
        return None
    candidate = replace(schedule, _hybrid_fp32=True, za_pack=True, streaming_packing=True)
    try:
        estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
    except (ValueError, NotImplementedError):
        return None
    return candidate if estimate.workspace_bytes <= 1 << 30 else None


def lower(l):
    m, n = l.dot.shape
    k, lanes = l.dot.args[0].shape[1], l.lanes
    mr, tail = divmod(m, lanes)
    if not (1 <= mr <= 4 and 1 <= tail <= 4):
        raise ValueError('hybrid FP32 requires one to four ZA row tiles and one to four tail rows')
    nr = min(4 // mr, (n + lanes - 1) // lanes)
    if not nr or mr + nr + tail + tail * nr > 28:
        raise ValueError('hybrid FP32 exceeds its vector register budget')
    columns = []
    j, kk = l.value('i64'), l.value('i64')
    nj = l.binary(columns, 'mul', j, l.const(columns, nr * lanes))
    pg = l.emit(columns, 'arm_full_predicate', 'vpred')
    locations = []
    for c in range(nr):
        col = l.binary(columns, 'add', nj, l.const(columns, c * lanes))
        remaining = l.binary(columns, 'sub', l.const(columns, n), col)
        valid = l.binary(columns, 'gt', remaining, l.const(columns, 0), 'bool')
        safe = l.emit(columns, 'select', 'i64', valid, col, l.const(columns, 0))
        pn = l.emit(columns, 'arm_predicate', 'vpred', remaining)
        locations.append((col, safe, pn, valid))
    columns.append(Instruction('arm_za_zero'))
    inner = []
    av = [l.load_view(l.dot.args[0], (l.const(inner, r * lanes), kk), 0, pg, inner)
          for r in range(mr)]
    bv = [l.load_view(l.dot.args[1], (kk, safe), 1, pn, inner)
          for _, safe, pn, _ in locations]
    for r, a in enumerate(av):
        for c, b in enumerate(bv):
            inner.append(Instruction('arm_mopa', args=(pg, locations[c][2], a, b),
                                     attrs={'tile': r * nr + c}))
    accumulators, results, updates = [], [], []
    for r in range(tail):
        a = l.load_view(l.dot.args[0], (l.const(inner, mr * lanes + r), kk), -1, pg, inner)
        for c, b in enumerate(bv):
            accumulator, result = l.value('vf32'), l.value('vf32')
            updates.append(l.emit(inner, 'arm_fma', 'vf32', locations[c][2], accumulator, a, b,
                                  streaming=True))
            accumulators.append(accumulator)
            results.append(result)
    columns.append(Instruction('reduce_group', args=tuple(updates), attrs={
        'iv': kk, 'extent': k, 'accs': tuple(accumulators), 'results': tuple(results),
        'unroll': False}, body=inner))
    for r in range(mr):
        ri, stores = l.value('i64'), []
        row = l.binary(stores, 'add', l.const(stores, r * lanes), ri)
        l.output_row(stores, row, ri, [(r * nr + c, col, valid, pn)
                     for c, (col, _, pn, valid) in enumerate(locations)])
        columns.append(l.za_output_loop(ri, lanes, stores))
    for r in range(tail):
        for c, (col, _, pn, valid) in enumerate(locations):
            stores = []
            row = l.const(stores, mr * lanes + r)
            value = l.epilogue(l.output, row, col, pn, results[r * nr + c], stores, {})
            offset = l.binary(stores, 'add', l.binary(stores, 'mul', row, l.const(stores, n)), col)
            stores.append(Instruction('arm_store', args=(pn, offset, value), attrs={'output': 0}))
            columns.append(Instruction('if', args=(valid,), body=stores))
    body = [Instruction('for', attrs={'iv': j, 'extent': (n + nr * lanes - 1) // (nr * lanes)},
                        body=columns)]
    return l.make_program(l.prologue + body, l.packing())
