"""Project pure one-dimensional indexed expressions onto full two-field records."""

from .ir import arange
from .reference_ranges import interval
from .segmented import _index_progression, _regular_take


def project(branches, length):
    count = length // 2
    if count <= 1 or length > 2**31 - 1:
        return None
    pair = []
    for phase, root in enumerate(branches):
        cache = {}
        proven_reads = set()

        def visit(node):
            if node in cache:
                return cache[node]
            result = rewrite(node)
            cache[node] = result
            return result

        def rewrite(node):
            if node.op == 'constant' and not node.shape:
                return node
            if node.shape != (length,):
                return None
            if node.op == 'arange' and node.attr('start') == 0 and node.attr('step') == 1:
                return arange(phase, 2 * count, 2)
            if node.op == 'input':
                return node[phase:2 * count:2]
            if node.op == 'take' and node.args[0].op == 'input' and node.attr('axis') == 0:
                positions = visit(node.args[1])
                if positions is not None and len(node.args[0].shape) == 1:
                    view = _regular_take(node.args[0], positions, 0)
                    if view is not None:
                        proven_reads.add(node)
                    return view
                return None
            if node.op == 'select':
                mask = visit(node.args[0])
                bounds = interval(mask, {}) if mask is not None else None
                if bounds is not None and bounds.low == bounds.high:
                    return visit(node.args[1 if bounds.low else 2])
                return None
            if node.op not in {'floor_div', 'add', 'sub', 'mul', 'lt', 'le', 'gt', 'ge'}:
                return None
            a, b = (visit(arg) for arg in node.args)
            if a is None or b is None:
                return None
            if node.op == 'floor_div':
                progression = _index_progression(a)
                if progression is None or b.op != 'constant' or b.shape:
                    return None
                first, step = progression
                divisor = b.attr('value')
                if first < 0 or step <= 0 or divisor <= 0 or step % divisor:
                    return None
                start, increment = first // divisor, step // divisor
                return arange(start, start + count * increment, increment)
            return a._binary(b, node.op)

        result = visit(root)
        if result is None or not proven_reads or result.shape != (count,) or result.dtype != root.dtype:
            return None
        pair.append(result)
    return tuple(pair)
