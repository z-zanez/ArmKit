"""Register-blocked SVE products for composable batched matrix expressions."""

import itertools
import math

from .lowering import Instruction


def expanded_row_axis(node):
    """Find an independent producer axis whose lanes map to consecutive result rows."""
    if (node.op not in {'matmul', 'batched_matmul'} or node.shape[-1] != 1
            or node.dtype.value not in {'f32', 'i32'}):
        return None
    left, _ = node.args
    if left.op != 'reshape' or not all(type(d) is int and d > 0 for d in left.shape):
        return None
    producer = left.args[0]
    leaf = producer
    while leaf.op in {'reshape', 'transpose', 'window', 'index', 'broadcast_to', 'cast'}:
        leaf = leaf.args[0]
    if (leaf.op != 'input' or not all(type(d) is int and d > 0 for d in leaf.shape + producer.shape)
            or math.prod(left.shape) <= math.prod(leaf.shape)):
        return None
    inner = 1
    rows, k = left.shape[-2:]
    for axis in reversed(range(len(producer.shape))):
        width = producer.shape[axis]
        if inner == k and width > 1 and rows % width == 0:
            return axis
        inner *= width
        if inner > k:
            break
    return None


def _static_suffix(l, source, prefix, offsets, body):
    """Map constant minor coordinates through views without flattening a dynamic prefix."""
    while source not in l.materialized and source not in l.region_values:
        if source.op not in ('reshape', 'transpose'):
            break
        parent = source.args[0]
        rank = len(prefix)
        if parent.shape[:rank] != source.shape[:rank]:
            break
        if source.op == 'transpose':
            axes = source.attr('axes')
            if axes[:rank] != tuple(range(rank)):
                break
            offsets = tuple(offsets[axes.index(i)-rank] for i in range(rank, len(axes)))
        else:
            linear = 0
            for index, dim in zip(offsets, source.shape[rank:]):
                linear = linear * dim + index
            digits = []
            for dim in reversed(parent.shape[rank:]):
                linear, remainder = divmod(linear, dim)
                digits.append(remainder)
            offsets = tuple(reversed(digits))
        source = parent
    return l.expression(source, prefix + tuple(l.const(body, i) for i in offsets), body, {})


def _expanded_rows(l, node, axis):
    from .window_input import _window_access
    a, b = node.args
    producer = a.args[0]
    expand = a.shape[-1] <= 32 - 6 and a.shape[-2] > producer.shape[axis]
    access = _window_access(l, producer, axis) if expand else None

    def loop(dense=None, *, unroll=expand):
        outer, batch = [], l.value('i64')
        coordinates = l.unravel(node.shape[:-2], batch, outer)
        left = l.broadcast_indices(outer, coordinates, a.shape[:-2])
        right = l.broadcast_indices(outer, coordinates, b.shape[:-2])
        return _stripe_loop(l, node, axis, batch, outer, coordinates, left, right, dense, unroll)

    body = [l.workspace_begin(node)]
    if access is None or access[1] is None or access[0].dtype.value not in {'f32', 'i8', 'u8'}:
        return body + [loop()]
    # A fixed stream pitch avoids generating both wide and narrow index
    # arithmetic for every tap. Keep the arbitrary-stride fallback compact.
    pitch = l.view_stride(access[0], access[1], body)
    dense = l.binary(body, 'eq', pitch, l.const(body, 1), 'bool')
    other = l.emit(body, 'logical_not', 'bool', dense)
    body.append(Instruction('if', args=(dense,), body=[loop(access)]))
    body.append(Instruction('if', args=(other,), body=[loop(unroll=False)]))
    return body


def _stripe_overlap(access, producer, axis, stripes, lanes):
    """Find the suffix coordinate that aliases a shift in the preceding row."""
    if access is None or not axis:
        return 1, 0, None
    first = next((i for i in range(axis+1, len(producer.shape)) if producer.shape[i] > 1), None)
    if first is None:
        return 1, 0, None
    run = math.gcd(stripes, producer.shape[axis-1])
    coords = list(range(len(producer.shape)))
    for kind, data in access[2]:
        if kind == 'reshape':
            mapping, rank = data
            coords = [coords[mapping[i]] if i in mapping else None for i in range(rank)]
        elif kind == 'transpose':
            coords = [coords[data.index(i)] for i in range(len(data))]
        else:
            window, selected, varying, _, bound = data
            tap = coords.pop()
            if coords[selected] == axis-1:
                if varying or tap != first:
                    break
                delta, remainder = divmod(window.attr('stride'), window.attr('dilation'))
                if remainder or not 0 < delta < producer.shape[tap]:
                    break
                # A single vector per row lets us unfold the entire short run.
                # The row origin is then always zero, even across batches.
                if (producer.shape[axis] <= lanes and 1 < run == producer.shape[axis-1]
                        and run <= 8 and run * math.prod(producer.shape[first:]) <= 192):
                    return run, delta, (first-axis-1, window.attr('dilation'), window.attr('padding')[0], bound)
                for count in range(min(4, run), 1, -1):
                    if run % count == 0:
                        return count, delta, None
                break
            if tap in (axis-1, first) or coords[selected] == first:
                break
            coords[selected] = None
    return 1, 0, None


def _stripe_loop(l, node, axis, batch, outer, coordinates, left, right, dense, unroll):
    a, b = node.args
    producer = a.args[0]
    width = producer.shape[axis]
    stripes_per_matrix = a.shape[-2] // width
    stripe, block, kk = (l.value('i64') for _ in range(3))
    rows, columns, reduction = [], [], []
    group = l.linear_offset(a.shape[:-2], left, outer)
    first_stripe = l.binary(outer, 'mul', group, l.const(outer, stripes_per_matrix))
    count, delta, bounds = (1, 0, None)
    if unroll and 2*a.shape[-1]+6 > 32:
        count, delta, bounds = _stripe_overlap(dense, producer, axis, stripes_per_matrix, l.lanes)
    start = stripe if count == 1 else l.binary(rows, 'mul', stripe, l.const(rows, count))
    prefix = l.unravel(producer.shape[:axis], l.binary(rows, 'add', first_stripe, start), rows)
    first_row = l.binary(rows, 'mul', start, l.const(rows, width))
    local = l.binary(columns, 'mul', block, l.const(columns, l.lanes))
    row = l.binary(columns, 'add', first_row, local)
    predicate = l.emit(columns, 'arm_predicate', 'vpred',
                       l.binary(columns, 'sub', l.const(columns, width), local))
    floating = node.dtype.floating
    vector, scalar = ('vf32', 'f32') if floating else ('vi32', 'i32')
    splat = 'arm_splat' if floating else 'arm_splat_i32'

    def load(body, taps, indices=()):
        positions = prefix + (local,) + taps
        if dense is not None:
            from .window_input import _read
            return _read(l, dense, positions, predicate, body, dense=True, constants=dict(zip(taps, indices)))
        return l.vector_expression(producer, positions, axis, predicate, body, {})

    def accumulate(body, acc, lhs, rhs):
        if floating:
            return l.emit(body, 'arm_fma', vector, predicate, acc, lhs, rhs)
        term = l.emit(body, 'arm_integer_mul', vector, predicate, lhs, rhs)
        return l.emit(body, 'arm_integer_add', vector, predicate, acc, term)

    initial = l.emit(columns, splat, vector, l.const(columns, 0, scalar))
    shape = producer.shape[axis+1:]
    # Small static reductions share their coefficients across all stripes.
    # Bound expansion by the vector register file and preserve reduction order.
    if unroll:
        results = [initial] * count
        weights = []
        for k in range(a.shape[-1]):
            rhs = _static_suffix(l, b, right, (k, 0), outer)
            weights.append(l.emit(outer, splat, vector, l.cast(outer, rhs, scalar)))
        # Walk source rows in order. Each output sees its original reduction
        # order, while adjacent accumulators consume the same load immediately.
        extent = list(shape)
        inner = 1
        if count > 1:
            shifted = next(i for i, n in enumerate(shape) if n > 1)
            extent[shifted] += (count-1)*delta
            inner = math.prod(shape[shifted+1:])
        if bounds is not None:
            position, spacing, pad, limit = bounds
        for k, indices in enumerate(itertools.product(*(range(n) for n in extent))):
            if bounds is not None and not 0 <= indices[position]*spacing-pad < limit:
                lhs = initial
            else:
                taps = tuple(l.const(columns, i) for i in indices)
                lhs = load(columns, taps, indices)
            for i in range(count):
                weight = k - i*delta*inner
                if 0 <= weight < len(weights):
                    results[i] = accumulate(columns, results[i], lhs, weights[weight])
    else:
        acc, result = l.value(vector), l.value(vector)
        taps = l.unravel(shape, kk, reduction)
        rhs = l.expression(b, right + (kk, l.const(reduction, 0)), reduction, {})
        rhs = l.emit(reduction, splat, vector, l.cast(reduction, rhs, scalar))
        update = accumulate(reduction, acc, load(reduction, taps), rhs)
        columns.append(Instruction('reduce', result, (update,),
                                   {'iv': kk, 'extent': a.shape[-1], 'acc': acc, 'initial': initial},
                                   reduction))
        results = [result]
    base, _ = l.materialized[node]
    offset = l.linear_offset(node.shape, coordinates + (row, l.const(columns, 0)), columns, base // 4)
    for i, result in enumerate(results):
        address = offset if not i else l.binary(columns, 'add', offset, l.const(columns, i*width))
        columns.append(Instruction('arm_workspace_store' if floating else 'arm_workspace_store_i32',
                                   args=(predicate, address, result)))
    rows.append(Instruction('for', attrs={'iv': block, 'extent': (width+l.lanes-1)//l.lanes}, body=columns))
    outer.append(Instruction('for', attrs={'iv': stripe, 'extent': stripes_per_matrix // count}, body=rows))
    return Instruction('for', attrs={'iv': batch, 'extent': math.prod(node.shape[:-2])}, body=outer)


def materialize_matmul(l, node):
    if not math.prod(node.shape): return []
    a, b = node.args
    axis = expanded_row_axis(node)
    if axis is not None and a not in l.materialized and a not in l.region_values:
        return _expanded_rows(l, node, axis)
    m, n = node.shape[-2:]
    bm, bn, _ = l.schedule.tile
    floating = node.dtype.floating
    vector, scalar = ('vf32', 'f32') if floating else ('vi32', 'i32')
    splat = 'arm_splat' if floating else 'arm_splat_i32'
    outer, batch = [], l.value('i64')
    coordinates = l.unravel(node.shape[:-2], batch, outer)
    left = l.broadcast_indices(outer, coordinates, a.shape[:-2])
    right = l.broadcast_indices(outer, coordinates, b.shape[:-2])

    def tile(body, row_base, height):
        columns, reduction = [], []
        group, kk = l.value('i64'), l.value('i64')
        start = l.binary(columns, 'mul', group, l.const(columns, bn))
        pieces = []
        cache = {}
        for offset in range(0, bn, l.lanes):
            col = l.binary(columns, 'add', start, l.const(columns, offset))
            remaining = l.binary(columns, 'sub', l.const(columns, n), col)
            predicate = l.emit(columns, 'arm_predicate', 'vpred', remaining)
            rhs = l.vector_expression(b, right + (kk, col), len(b.shape)-1, predicate, reduction, cache)
            pieces.append((col, predicate, rhs))
        accs, updates, results, stores = [], [], [], []
        initial = l.emit(columns, splat, vector, l.const(columns, 0, scalar))
        for r in range(height):
            row = l.binary(columns, 'add', row_base, l.const(columns, r))
            lhs = l.cast(reduction, l.expression(a, left + (row, kk), reduction, {}), scalar)
            lhs = l.emit(reduction, splat, vector, lhs)
            for col, predicate, rhs in pieces:
                acc, result = l.value(vector), l.value(vector)
                if floating:
                    update = l.emit(reduction, 'arm_fma', vector, predicate, acc, lhs, rhs)
                else:
                    product = l.emit(reduction, 'arm_integer_mul', vector, predicate, lhs, rhs)
                    update = l.emit(reduction, 'arm_integer_add', vector, predicate, acc, product)
                accs.append(acc)
                updates.append(update)
                results.append(result)
                stores.append((row, col, predicate, result))
        columns.append(Instruction('reduce_group', args=tuple(updates), attrs={
            'iv': kk, 'extent': a.shape[-1], 'accs': tuple(accs), 'results': tuple(results),
            'initials': (initial,) * len(accs)}, body=reduction))
        base, _ = l.materialized[node]
        for row, col, predicate, result in stores:
            offset = l.linear_offset(node.shape, coordinates + (row, col), columns, base // 4)
            columns.append(Instruction('arm_workspace_store' if floating else 'arm_workspace_store_i32',
                                       args=(predicate, offset, result)))
        body.append(Instruction('for', attrs={'iv': group, 'extent': (n+bn-1)//bn}, body=columns))

    if m // bm:
        rows, iv = [], l.value('i64')
        row_base = l.binary(rows, 'mul', iv, l.const(rows, bm))
        tile(rows, row_base, bm)
        outer.append(Instruction('for', attrs={'iv': iv, 'extent': m//bm}, body=rows))
    if m % bm:
        tile(outer, l.const(outer, m//bm*bm), m % bm)
    return [l.workspace_begin(node), Instruction('for', attrs={'iv': batch, 'extent': math.prod(node.shape[:-2])}, body=outer)]
