"""Move permutations through private pointwise regions, not through arithmetic.

A projection lists source axes in result order; None inserts a broadcast axis.
Input views absorb it in addresses. No reduction, rounding or effect is moved.
"""
from dataclasses import replace

from .access_analysis import AccessAnalysis
from .ir import Kernel, Tensor
from .partition import POINTWISE
from .types import TensorType


def _trim(projection):
    first = next((i for i, axis in enumerate(projection) if axis is not None), len(projection))
    return projection[first:]


def _region(root, users, outputs, access):
    states, children, retained, transformed = {}, {}, set(), {}
    initial = (root, tuple(range(len(root.shape))))
    pending = [initial]
    while pending:
        state = pending.pop()
        if state in states:
            continue
        node, projection = state
        identity = projection == tuple(range(len(node.shape)))
        # Only the root must be opened despite an identity projection.
        if (identity and node is not root and node.op != 'transpose') or access.view(node) is not None or node.op == 'constant':
            states[state] = 'leaf'
            retained.add(node)
            continue
        if node.op == 'transpose':
            axes = node.attr('axes')
            args = ((node.args[0], _trim(tuple(None if a is None else axes[a] for a in projection))),)
            states[state] = 'transpose'
        elif node.op in POINTWISE and node.op != 'after':
            if node in transformed and transformed[node] != projection:
                return None
            transformed[node] = projection
            args = []
            for arg in node.args:
                leading = len(node.shape) - len(arg.shape)
                args.append((arg, _trim(tuple(None if a is None or a < leading else a-leading
                                             for a in projection))))
            args = tuple(args)
            states[state] = 'pointwise'
        else:
            return None
        children[state] = args
        pending.extend(reversed(args))

    visited = {node for node, _ in states}
    # Moving a shared computation must not create a second evaluation/layout.
    if any(node in outputs or not users[node] <= visited for node in transformed):
        return None
    reachable, pending = set(), list(retained)
    while pending:
        node = pending.pop()
        if node in reachable:
            continue
        if node in transformed:
            return None
        reachable.add(node)
        pending.extend(node.args)

    result = {}
    pending = [(initial, False)]
    while pending:
        state, ready = pending.pop()
        if state in result:
            continue
        node, projection = state
        if not ready and state in children:
            pending.append((state, True))
            pending.extend((arg, False) for arg in reversed(children[state]))
            continue
        shape = tuple(1 if a is None else node.shape[a] for a in projection)
        if states[state] == 'leaf':
            axes = tuple(a for a in projection if a is not None)
            value = node if axes == tuple(range(len(node.shape))) else node.transpose(*axes)
            if None in projection:
                value = value[tuple(None if a is None else slice(None) for a in projection)]
        elif states[state] == 'transpose':
            value = result[children[state][0]]
            value = replace(value, source=value.source.merge(node.source))
        else:
            args = tuple(result[arg] for arg in children[state])
            attrs = (('shape', shape),) if node.op == 'broadcast_to' else node.attrs
            value = Tensor(node.op, TensorType(shape, node.dtype), args, attrs, source=node.source)
        result[state] = value
    return result[initial], visited


def propagate_transposes(kernel):
    """Resolve private pointwise layout demands without operator-specific rules.

    Non-input indexing, reductions, control flow and effects are boundaries.
    Shared producers keep their existing representation. This is conversion
    placement, not an automatic promise of a profitable fused implementation.
    """
    return _propagate_regions(kernel, 'transpose', _region)


def _propagate_regions(kernel, operation, region_builder):
    candidates = [node for node in kernel.nodes if node.op == operation]
    if not candidates:
        return kernel
    access = AccessAnalysis()
    users = {node: set() for node in kernel.nodes}
    for node in kernel.nodes:
        for arg in node.args:
            users[arg].add(node)
    outputs, replacements, claimed = set(kernel.outputs), {}, set()
    for node in reversed(candidates):
        if node in claimed or access.view(node) is not None:
            continue
        region = region_builder(node, users, outputs, access)
        if region is not None:
            replacements[node], visited = region
            claimed.update(visited - {node})
    if not replacements:
        return kernel
    return _rewrite_regions(kernel, replacements)


def _rewrite_regions(kernel, replacements):
    """Graft proved replacement regions while preserving external DAG sharing."""
    mapping, grafted = {}, {}
    def graft(value):
        if value in mapping:
            return mapping[value]
        if value in grafted:
            return grafted[value]
        args = tuple(graft(a) for a in value.args)
        grafted[value] = value if args == value.args else replace(value, args=args)
        return grafted[value]

    for node in kernel.nodes:
        if node in replacements:
            mapping[node] = graft(replacements[node])
        else:
            args = tuple(mapping[a] for a in node.args)
            mapping[node] = node if args == node.args else replace(node, args=args)
    return Kernel(kernel.name, tuple(mapping[n] for n in kernel.outputs), locations=kernel.locations)
