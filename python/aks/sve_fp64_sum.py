"""Terminal FP64 sums over masked vector expressions and affine views."""
import math

from .lowering import Instruction


def shared_sums(kernel, supported):
    sums = tuple(n for n in kernel.nodes if n.op == 'sum')
    if not 2 <= len(sums) <= 8:
        return ()
    shape = sums[0].args[0].shape
    if (len(shape) != 1 or type(shape[0]) is not int or shape[0] <= 0 or
            any(n.shape or n.args[0].shape != shape or n.args[0].dtype.value != 'f64'
                or n.dtype.value != 'f64' for n in sums)):
        return ()
    if any(any(type(s) is not int for s in out.shape) or math.prod(out.shape) > len(sums)
           for out in kernel.outputs):
        return ()
    # Each reduction must share input data with another reduction. Traverse up
    # to input leaves so that different affine fields of one array also qualify.
    sources = set()
    used = set()
    shared = set()
    groups = []
    for node in sums:
        pending, seen, inputs = [node.args[0]], set(), set()
        while pending:
            term = pending.pop()
            if term in seen:
                continue
            seen.add(term)
            if not supported(term) or (not term.shape and term.dtype.value != 'f64'):
                return ()
            if term.op == 'input' and term.shape:
                inputs.add(term)
            pending.extend(term.args)
        sources.update(seen)
        shared.update(used & inputs)
        used.update(inputs)
        groups.append(inputs)
    if any(not inputs & shared for inputs in groups):
        return ()
    # Only pointwise consumers can use these scalar statistics directly.
    allowed = {'constant', 'arange', 'add', 'sub', 'mul', 'div', 'floor', 'cast',
               'eq', 'ne', 'lt', 'le', 'gt', 'ge', 'select'}
    if any(n.op not in allowed for n in set(kernel.nodes) - sources - set(sums)):
        return ()
    return sums


def byte_records(driver, length):
    """Complete byte fields of a little-endian word, with unit stride guarded by the caller."""
    if not driver.target.triple.startswith('aarch64-'):
        return {}
    by_input = {}
    for node in driver.kernel.nodes:
        if node.op != 'index' or node.shape != (length,) or node.dtype.value not in {'u8', 'i8'}:
            continue
        view = driver._access_analysis.view(node)
        if (view is None or len(view.leaf.shape) != 1 or view.axes[0].input_axis != 0
                or view.axes[0].multiplier != 8 or view.origin[0] < 0):
            continue
        base, byte = divmod(view.origin[0], 8)
        if (base + length) * 8 <= view.leaf.shape[0]:
            by_input.setdefault((view.leaf, base * 8), {})[byte] = node
    return {key: fields for key, fields in by_input.items() if len(fields) == 8}


def shared_body(driver, sums, contiguous, records=None):
    body, inner = [], []
    lanes = driver.lanes
    count, tail = divmod(sums[0].args[0].shape[0], lanes)
    zero = driver.const(body, 0., 'f64')
    ordered = [dict(n.attrs).get('order', 'ordered') == 'ordered' for n in sums]
    totals = [zero] * len(sums)

    def values(block, column, mask, active):
        cache = {}
        for (leaf, origin), fields in (records or {}).items():
            address = driver.binary(block, 'mul', column, driver.const(block, 8))
            address = driver.binary(block, 'add', address, driver.const(block, origin))
            word = driver.emit(block, 'arm_f64_record_load', 'vi64', mask, address,
                               input=driver.inputs[leaf], active_bytes=active * 8)
            for byte, field in fields.items():
                cache[field] = driver.emit(block, 'arm_f64_record_field', 'vi64', mask, word,
                                           byte=byte, signed=leaf.dtype.value == 'i8')
        return [driver.vector(n.args[0], (column,), mask, block, cache, contiguous)
                for n in sums]

    if count:
        group = driver.value('i64')
        mask = driver.emit(body, 'arm_f64_all_true', 'vpred64')
        col = driver.binary(inner, 'mul', group, driver.const(inner, lanes))
        accs = tuple(driver.value('f64' if keep else 'vf64') for keep in ordered)
        vec_zero = driver.emit(body, 'arm_f64_splat', 'vf64', zero) if not all(ordered) else None
        initials = tuple(zero if keep else vec_zero for keep in ordered)
        updates = tuple(driver.emit(inner, 'arm_f64_ordered_sum' if keep else 'arm_f64_add',
                                    acc.dtype, mask, acc, value) for keep, acc, value in
                        zip(ordered, accs, values(inner, col, mask, lanes)))
        results = tuple(driver.value(acc.dtype) for acc in accs)
        body.append(Instruction('reduce_group', args=updates, attrs=dict(
            iv=group, extent=count, accs=accs, initials=initials, results=results), body=inner))
        totals = [v if keep else driver.emit(body, 'arm_f64_horizontal_sum', 'f64', mask, v)
                  for keep, v in zip(ordered, results)]
    if tail:
        mask = driver.emit(body, 'arm_f64_predicate', 'vpred64', driver.const(body, tail))
        for i, value in enumerate(values(body, driver.const(body, count * lanes), mask, tail)):
            if ordered[i]:
                totals[i] = driver.emit(body, 'arm_f64_ordered_sum', 'f64', mask, totals[i], value)
            else:
                part = driver.emit(body, 'arm_f64_horizontal_sum', 'f64', mask, value)
                totals[i] = driver.binary(body, 'add', totals[i], part, 'f64')
    return body, totals


def terminal_sum(driver, node, contiguous):
    source = node.args[0]
    prefix, length = source.shape[:-1], source.shape[-1]
    if not math.prod(prefix):
        return []
    ordered = dict(node.attrs).get('order', 'ordered') == 'ordered'
    lanes = driver.lanes
    width = min(driver.schedule.tile[1] // lanes, max(1, length // lanes))
    row, group = driver.value('i64'), driver.value('i64')
    body, inner = [], []
    coords = driver.unravel(prefix, row, body)
    zero = driver.const(body, 0.0, 'f64')
    full = driver.emit(body, 'arm_f64_all_true', 'vpred64')
    total = zero

    def load(column, mask, block):
        return driver.vector(source, coords + (column,), mask, block, {}, contiguous)

    groups, remainder = divmod(length, width * lanes)
    if groups:
        start = driver.binary(inner, 'mul', group, driver.const(inner, width * lanes))
        dtype = 'f64' if ordered else 'vf64'
        accs = tuple(driver.value(dtype) for _ in range(1 if ordered else width))
        updates = []
        carry = accs[0]
        for position in range(width):
            column = driver.binary(inner, 'add', start, driver.const(inner, position * lanes))
            value = load(column, full, inner)
            if ordered:
                carry = driver.emit(inner, 'arm_f64_ordered_sum', dtype, full, carry, value)
            else:
                updates.append(driver.emit(inner, 'arm_f64_add', dtype, full, accs[position], value))
        results = tuple(driver.value(dtype) for _ in accs)
        initial = zero if ordered else driver.emit(body, 'arm_f64_splat', dtype, zero)
        body.append(Instruction('reduce_group', args=(carry,) if ordered else tuple(updates),
                    attrs=dict(iv=group, extent=groups, accs=accs, results=results,
                               initials=(initial,) * len(accs)), body=inner))
        total = results[0]
        if not ordered:
            for result in results[1:]:
                total = driver.emit(body, 'arm_f64_add', 'vf64', full, total, result)
            total = driver.emit(body, 'arm_f64_horizontal_sum', 'f64', full, total)
    for offset in range(0, remainder, lanes):
        predicate = driver.emit(body, 'arm_f64_predicate', 'vpred64', driver.const(body, remainder - offset))
        value = load(driver.const(body, length - remainder + offset), predicate, body)
        if ordered:
            total = driver.emit(body, 'arm_f64_ordered_sum', 'f64', predicate, total, value)
        else:
            tail = driver.emit(body, 'arm_f64_horizontal_sum', 'f64', predicate, value)
            total = driver.binary(body, 'add', total, tail, 'f64')
    address = row
    if driver.schedule.output_layout == 'strided':
        address = driver.const(body, 0)
        for axis, coord in enumerate(coords):
            stride = driver.emit(body, 'stride', 'i64', slot=driver.output_stride_slots[0] + axis)
            address = driver.binary(body, 'add', address, driver.binary(body, 'mul', coord, stride))
    body.append(Instruction('arm_f64_scalar_store', args=(address, total), attrs={'output': 0}))
    return [Instruction('for', attrs=dict(iv=row, extent=math.prod(prefix)), body=body)]
