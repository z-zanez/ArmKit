"""Stable counting order when a key has a small, graph-visible candidate domain."""
from .lowering import Instruction


def domain_hint(lowerer, keys):
    if keys.dtype.value != 'i32' or len(keys.shape) != 1:
        return None
    origin = keys
    while origin.op == 'reshape':
        origin = origin.args[0]
    if origin not in lowerer.kernel.inputs or origin.op != 'input':
        return None
    # Comparing the same keys to a range supplies a cost hint. Values outside
    # that range remain legal and must take the ordinary comparison sort.
    for node in lowerer.kernel.nodes:
        if node.op != 'eq':
            continue
        for view, labels in (node.args, node.args[::-1]):
            if (view.op == 'reshape' and view.shape == (keys.shape[0], 1)
                    and labels.op == 'arange' and labels.attr('start') == 0
                    and labels.attr('step') == 1 and 0 < labels.shape[0] <= keys.shape[0]):
                while view.op == 'reshape':
                    view = view.args[0]
                if view is origin:
                    return labels.shape[0]
    return None


def guarded_order(lowerer, keys, results, cursor, bins, network):
    length = keys.shape[0]
    body = [lowerer.workspace_begin(cursor)]
    zero = lowerer.const(body, 0, 'i32')
    one = lowerer.const(body, 1, 'i32')
    limit = lowerer.const(body, bins, 'i32')

    def loop(target, extent, emit):
        iv, inner = lowerer.value('i64'), []
        emit(iv, inner)
        target.append(Instruction('for', attrs={'iv': iv, 'extent': extent}, body=inner))

    loop(body, bins, lambda i, code: lowerer.materialized_store(cursor, (i,), zero, code))
    i, valid, all_valid = lowerer.value('i64'), lowerer.value('bool'), lowerer.value('bool')
    check = []
    key = lowerer.expression(keys, (i,), check, {})
    low = lowerer.emit(check, 'ge', 'bool', key, zero)
    high = lowerer.emit(check, 'lt', 'bool', key, limit)
    within = lowerer.emit(check, 'and', 'bool', low, high)
    safe = lowerer.cast(check, lowerer.emit(check, 'select', 'i32', within, key, zero), 'i64')
    count = lowerer.materialized_load(cursor, (safe,), check)
    lowerer.materialized_store(cursor, (safe,), lowerer.emit(check, 'add', 'i32', count, one), check)
    update = lowerer.emit(check, 'and', 'bool', valid, within)
    initial = lowerer.const(body, True, 'bool')
    body.append(Instruction('reduce', all_valid, (update,), {
        'iv': i, 'acc': valid, 'initial': initial, 'extent': length}, check))

    fast = []

    def prefix(i, code):
        following = lowerer.emit(code, 'add', 'i64', i, lowerer.const(code, 1))
        left = lowerer.materialized_load(cursor, (i,), code)
        right = lowerer.materialized_load(cursor, (following,), code)
        total = lowerer.emit(code, 'add', 'i32', left, right)
        lowerer.materialized_store(cursor, (following,), total, code)

    loop(fast, bins - 1, prefix)

    def place(i, code):
        # Walking backwards assigns equal keys their original relative order.
        source = lowerer.emit(code, 'sub', 'i64', lowerer.const(code, length - 1), i)
        key = lowerer.expression(keys, (source,), code, {})
        bucket = lowerer.cast(code, key, 'i64')
        end = lowerer.materialized_load(cursor, (bucket,), code)
        slot = lowerer.emit(code, 'sub', 'i32', end, one)
        lowerer.materialized_store(cursor, (bucket,), slot, code)
        dest = lowerer.cast(code, slot, 'i64')
        lowerer.materialized_store(results[0], (dest,), key, code)
        lowerer.materialized_store(results[1], (dest,), lowerer.cast(code, source, 'i32'), code)

    loop(fast, length, place)
    body.append(Instruction('if', args=(all_valid,), body=fast))
    fallback = lowerer.emit(body, 'logical_not', 'bool', all_valid)
    body.append(Instruction('if', args=(fallback,), body=network))
    return body
