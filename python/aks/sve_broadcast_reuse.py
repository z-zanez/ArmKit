"""Retain bounded broadcast operands across an inner repeated axis."""
import math
from .lowering import Instruction


def retained_vectors(nodes, shape):
    """Choose a bounded set of costly vectors broadcast over repeated rows."""
    candidates, seen = [], set()

    def cost(node, visited):
        if node in visited:
            return 0, False
        visited.add(node)
        own = 4 if node.op in {'sqrt', 'div'} else int(node.op in {'add', 'sub', 'mul'})
        total = own
        expensive = node.op in {'sqrt', 'div'}
        for arg in node.args:
            subtotal, has_expensive = cost(arg, visited)
            total += subtotal
            expensive |= has_expensive
        return total, expensive

    def visit(node):
        if node in seen:
            return
        seen.add(node)
        if (len(node.shape) == len(shape) and node.shape[:-2] == shape[:-2]
                and node.shape[-2:] == (1, shape[-1])):
            work, expensive = cost(node, set())
            if work >= 8 or expensive:
                candidates.append((node, work))
                return
        for arg in node.args:
            visit(arg)

    for node in nodes:
        visit(node)
    # Short expensive expressions alone do not justify changing traversal.
    # Enrich an already profitable retained-vector traversal instead.
    if not any(work >= 8 for _, work in candidates):
        return ()
    if len(candidates) <= 4:
        return tuple(node for node, _ in candidates)
    # Preserve the existing arithmetic-heavy choices before filling spare
    # vector registers with short expressions containing division or sqrt.
    primary = [node for node, work in candidates if work >= 8]
    if len(primary) > 4:
        return ()
    extra = sorted(((node, work) for node, work in candidates if work < 8),
                   key=lambda item: -item[1])
    selected = set(primary + [node for node, _ in extra[:4-len(primary)]])
    return tuple(node for node, _ in candidates if node in selected)


def output(lowerer, outputs):
    shape = outputs[0][1].shape
    if (len(shape) < 2 or shape[-2] < 2 or not math.prod(shape)
            or any(node.shape != shape for _, node in outputs)):
        return None
    candidates = retained_vectors((node for _, node in outputs), shape)
    if not candidates:
        return None

    # Output buffers are disjoint by the binding contract. Moving the repeated
    # axis inward preserves each element's arithmetic while retaining up to
    # four broadcast vectors instead of recomputing them at every level.
    from .vector_domain import evaluate
    from .sve_reduction import _OUTPUT_STORES
    row, column, repeated = (lowerer.value('i64') for _ in range(3))
    outer, columns, inner = [], [], []
    col = lowerer.binary(columns, 'mul', column, lowerer.const(columns, lowerer.lanes))
    predicate = lowerer.emit(columns, 'arm_predicate', 'vpred',
        lowerer.binary(columns, 'sub', lowerer.const(columns, shape[-1]), col))
    prefix = tuple(lowerer.unravel(shape[:-2], row, columns))
    cached = {}
    invariant_indices = (*prefix, lowerer.const(columns, 0), col)
    for node in candidates:
        lowerer.vector_expression(node, invariant_indices, len(shape)-1, predicate, columns, cached)
    indices = (*prefix, repeated, col)
    for output_id, node in outputs:
        value, = evaluate(lowerer, (node,), indices, len(shape)-1, predicate, inner, cached)
        offset = lowerer.output_offset(shape, indices, inner)
        inner.append(Instruction(_OUTPUT_STORES[node.dtype.value], args=(predicate, offset, value),
                                 attrs={'output': output_id}))
    columns.append(Instruction('for', attrs={'iv': repeated, 'extent': shape[-2]}, body=inner))
    outer.append(Instruction('for', attrs={'iv': column, 'extent': (shape[-1]+lowerer.lanes-1)//lowerer.lanes}, body=columns))
    return [Instruction('for', attrs={'iv': row, 'extent': math.prod(shape[:-2])}, body=outer)]
