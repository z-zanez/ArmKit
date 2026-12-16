"""Use proven integer row envelopes to bypass untouched private-state updates."""
import math

from .lowering import Instruction


def _row(node, height):
    while node.op == 'broadcast_to':
        node = node.args[0]
    if node.shape != (height, 1):
        return False
    while node.op == 'reshape':
        node = node.args[0]
    return (node.op == 'arange' and node.shape == (height,)
            and node.attr('start') == 0 and node.attr('step') == 1)


def _bound(node, width, materialized):
    if node.dtype.value != 'i32' or node.shape not in {(), (width,), (1, width), (1,), (1, 1)}:
        return False
    pending, seen = [node], set()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        if value in materialized:
            continue
        if value.op not in {'constant', 'add', 'sub', 'mul', 'minimum', 'maximum', 'reshape', 'broadcast_to'}:
            return False
        pending.extend(value.args)
    return True


def envelope(predicate, height, width, materialized):
    if predicate.op in {'logical_and', 'logical_or'}:
        left, right = (envelope(a, height, width, materialized) for a in predicate.args)
        if left is None or right is None:
            return (left or right) if predicate.op == 'logical_and' else None
        return predicate.op, left, right
    if predicate.op not in {'lt', 'le', 'gt', 'ge', 'eq'}:
        return None
    a, b = predicate.args
    op = predicate.op
    if not _row(a, height):
        a, b = b, a
        op = {'lt': 'gt', 'le': 'ge', 'gt': 'lt', 'ge': 'le', 'eq': 'eq'}[op]
    if not _row(a, height) or not _bound(b, width, materialized):
        return None
    # Row coordinates must broadcast on the first dimension, never columns.
    if a.shape not in {(height, 1), (height, width)}:
        return None
    return op, b


def plan(driver, source, destination):
    shape = source.shape
    if (source.type != destination.type or source.dtype.value != 'f32'
            or len(shape) != 2 or not driver.lanes <= shape[0] < 2**31
            or (shape[1] != 1 and shape[1] < driver.lanes) or source.op != 'select'):
        return None
    height, width = shape
    bounds, value = [], source
    for _ in range(4):
        if value.op != 'select':
            break
        interval = envelope(value.args[0], height, width, driver.materialized)
        if interval is None:
            return None
        bounds.append(interval)
        value = value.args[2]
    if (value.type != source.type or value not in driver.materialized
            or driver.materialized[value][1] != 'f32'
            or driver.materialized[destination][1] != 'f32'):
        return None
    # Skipping a branch must not skip effects or an opaque nested operation.
    from .select_math import _ARITHMETIC, _LEAVES, costly
    pending, seen = [source], set()
    while pending:
        node = pending.pop()
        if node in seen or node in driver.materialized:
            continue
        if node.op not in _ARITHMETIC | _LEAVES:
            return None
        seen.add(node)
        pending.extend(node.args)
    if not costly(seen, shape):
        return None
    return bounds, value


def private_reads(driver, source, destination):
    """Prove private reads are disjoint before changing traversal order."""
    target = driver.materialized[destination][0]
    rotations = driver.workspace_rotations

    def disjoint(base):
        if base == target:
            return False
        left, right = rotations.get(base), rotations.get(target)
        if left and right and left[0] == target and right[0] == base and left[1] == right[1]:
            return True
        return not ({base, *(left[:1] if left else ())}
                    & {target, *(right[:1] if right else ())})

    pending, seen, reads = [source], set(), []
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node in driver.filling_materialized or node in driver.row_cache_values:
            return None
        if node in driver.materialized:
            base, storage = driver.materialized[node]
            if not disjoint(base):
                return None
            reads.append(node)
            continue
        pending.extend(node.args)
    return tuple(reads)


def retained_columns(driver, source, destination):
    """Retain at most four disjoint, completed private column vectors."""
    reads = private_reads(driver, source, destination)
    if reads is None:
        return ()
    columns = tuple(node for node in reads
                    if node.shape in {(source.shape[1],), (1, source.shape[1])}
                    and driver.materialized[node][1] in {'f32', 'i32'})
    return columns if 0 < len(columns) <= 4 else ()


def single_column(driver, source, destination, low, count, zero):
    """Vectorize contiguous rows when the column dimension is a singleton."""
    setup, body = [], []
    group = driver.value('i64')
    offset = driver.binary(body, 'mul', group, driver.const(body, driver.lanes))
    row = driver.binary(body, 'add', low, offset)
    pg = driver.emit(body, 'arm_predicate', 'vpred',
                     driver.binary(body, 'sub', count, offset))
    result = driver.vector_expression(source, (row, zero), 0, pg, body, {})
    base, _ = driver.materialized[destination]
    address = driver.linear_offset(source.shape, (row, zero), body, base // 4)
    body.append(Instruction('arm_workspace_store', args=(pg, address, result)))
    rounded = driver.binary(setup, 'add', count, driver.const(setup, driver.lanes - 1))
    groups = driver.binary(setup, 'idiv', rounded, driver.const(setup, driver.lanes))
    return [*setup, Instruction('for', attrs={'iv': group, 'extent': groups}, body=body)]


def lower(driver, source, destination):
    selected = plan(driver, source, destination)
    if selected is None:
        return None
    if source.shape[1] == 1 and private_reads(driver, source, destination) is None:
        return None
    bounds, fallback = selected
    outer, cache, extrema = [], {}, {}
    zero, height = driver.const(outer, 0), driver.const(outer, source.shape[0])

    requests = {}

    def request(tree):
        op = tree[0]
        if op in {'logical_and', 'logical_or'}:
            request(tree[1])
            request(tree[2])
        elif math.prod(tree[1].shape) > 1:
            node = tree[1]
            for operation, required in (('min', op in {'gt', 'ge', 'eq'}),
                                        ('max', op in {'lt', 'le', 'eq'})):
                if required:
                    requests[node, operation] = getattr(node.reshape(math.prod(node.shape)), operation)(0)

    for tree in bounds:
        request(tree)
    if requests:
        from .sve_integer_reduce import horizontal_values
        keys = tuple(requests)
        for start in range(0, len(keys), 4):
            group = keys[start:start + 4]
            values = horizontal_values(driver, tuple(requests[key] for key in group), (), outer)
            extrema.update((key, driver.cast(outer, value, 'i64')) for key, value in zip(group, values))

    def choose(op, a, b):
        condition = driver.binary(outer, op, a, b, 'bool')
        return driver.emit(outer, 'select', 'i64', condition, a, b)

    def extreme(node, operation):
        key = node, operation
        if key not in extrema:
            value = node
            if value.shape:
                value = getattr(value.reshape(math.prod(value.shape)), operation)(0)
            extrema[key] = driver.cast(outer, driver.expression(value, (), outer, cache), 'i64')
        return extrema[key]

    def interval(tree):
        op = tree[0]
        if op in {'logical_and', 'logical_or'}:
            a, b = interval(tree[1]), interval(tree[2])
            intersection = op == 'logical_and'
            return choose('gt' if intersection else 'lt', a[0], b[0]), \
                   choose('lt' if intersection else 'gt', a[1], b[1])
        low, high = zero, height
        if op in {'gt', 'ge', 'eq'}:
            low = extreme(tree[1], 'min')
            if op == 'gt':
                low = driver.binary(outer, 'add', low, driver.const(outer, 1))
        if op in {'lt', 'le', 'eq'}:
            high = extreme(tree[1], 'max')
            if op != 'lt':
                high = driver.binary(outer, 'add', high, driver.const(outer, 1))
        return choose('gt', low, zero), choose('lt', high, height)

    low, high = interval(bounds[0])
    for tree in bounds[1:]:
        other_low, other_high = interval(tree)
        low, high = choose('lt', low, other_low), choose('gt', high, other_high)
    low = choose('lt', low, height)
    high = choose('gt', high, low)
    active_count = driver.binary(outer, 'sub', high, low)
    local_row = driver.value('i64')
    rows = []
    row = driver.binary(rows, 'add', low, local_row)

    def columns(expression):
        group, body = driver.value('i64'), []
        column = driver.binary(body, 'mul', group, driver.const(body, driver.lanes))
        pg = driver.emit(body, 'arm_predicate', 'vpred',
                         driver.binary(body, 'sub', driver.const(body, source.shape[1]), column))
        result = driver.vector_expression(expression, (row, column), 1, pg, body, {})
        base, storage = driver.materialized[destination]
        offset = driver.linear_offset(source.shape, (row, column), body, base // 4)
        body.append(Instruction('arm_workspace_store', args=(pg, offset, result)))
        return [Instruction('for', attrs={'iv': group,
            'extent': (source.shape[1] + driver.lanes - 1) // driver.lanes}, body=body)]

    def copy_rows(begin, end):
        width = driver.const(outer, source.shape[1])
        start = driver.binary(outer, 'mul', begin, width)
        length = driver.binary(outer, 'mul', driver.binary(outer, 'sub', end, begin), width)
        rounded = driver.binary(outer, 'add', length, driver.const(outer, driver.lanes - 1))
        chunks = driver.binary(outer, 'idiv', rounded, driver.const(outer, driver.lanes))
        chunk, body = driver.value('i64'), []
        relative = driver.binary(body, 'mul', chunk, driver.const(body, driver.lanes))
        position = driver.binary(body, 'add', start, relative)
        pg = driver.emit(body, 'arm_predicate', 'vpred', driver.binary(body, 'sub', length, relative))
        src = driver.binary(body, 'add', driver.workspace_base(body, driver.materialized[fallback][0], 4), position)
        dst = driver.binary(body, 'add', driver.workspace_base(body, driver.materialized[destination][0], 4), position)
        value = driver.emit(body, 'arm_workspace_load', 'vf32', pg, src, splat=False)
        body.append(Instruction('arm_workspace_store', args=(pg, dst, value)))
        return Instruction('for', attrs={'iv': chunk, 'extent': chunks}, body=body)

    before, after = copy_rows(zero, low), copy_rows(high, height)
    if source.shape[1] == 1:
        active = single_column(driver, source, destination, low, active_count, zero)
        return [driver.workspace_begin(destination), *outer, before, *active, after]
    retained = retained_columns(driver, source, destination)
    if retained:
        group, body = driver.value('i64'), []
        column = driver.binary(body, 'mul', group, driver.const(body, driver.lanes))
        pg = driver.emit(body, 'arm_predicate', 'vpred',
                         driver.binary(body, 'sub', driver.const(body, source.shape[1]), column))
        cached = {}
        for node in retained:
            coordinates = (column,) if len(node.shape) == 1 else (zero, column)
            driver.vector_expression(node, coordinates, len(node.shape) - 1, pg, body, cached)
        result = driver.vector_expression(source, (row, column), 1, pg, rows, cached)
        base, storage = driver.materialized[destination]
        offset = driver.linear_offset(source.shape, (row, column), rows, base // 4)
        rows.append(Instruction('arm_workspace_store', args=(pg, offset, result)))
        body.append(Instruction('for', attrs={'iv': local_row, 'extent': active_count}, body=rows))
        active = Instruction('for', attrs={'iv': group,
            'extent': (source.shape[1] + driver.lanes - 1) // driver.lanes}, body=body)
    else:
        rows.extend(columns(source))
        active = Instruction('for', attrs={'iv': local_row, 'extent': active_count}, body=rows)
    return [driver.workspace_begin(destination), *outer, before,
            active, after]
