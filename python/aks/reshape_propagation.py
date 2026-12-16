"""Move linear shape demands through private pointwise expression regions."""
from dataclasses import replace
from math import prod

from .ir import Tensor
from .partition import POINTWISE
from .types import TensorType


def _region(root, users, outputs, access):
    source = root.args[0]
    if (source.shape == root.shape or any(type(d) is not int for d in (*source.shape, *root.shape))
            or not prod(root.shape)):
        return None
    allowed = POINTWISE - {'after', 'broadcast_to'}
    visited, transformed, leaves = {root}, set(), set()
    pending = [source]
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        if len(visited) > 256 or any(type(d) is not int for d in node.shape):
            return None
        if node.op == 'constant' or access.view(node) is not None:
            leaves.add(node)
        elif node.op in allowed and node.shape == source.shape:
            transformed.add(node)
            pending.extend(node.args)
        elif prod(node.shape) == 1 and node.op in allowed:
            leaves.add(node)
        else:
            return None
    if not transformed or any(node in outputs or not users[node] <= visited for node in transformed):
        return None
    # Retained scalar expressions must not depend on a moved full-size value.
    seen, pending = set(), list(leaves)
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node in transformed or node.op == 'after' or node.op.startswith('memory_'):
            return None
        pending.extend(node.args)
    result = {}
    pending = [(source, False)]
    while pending:
        node, ready = pending.pop()
        if node in result:
            continue
        if node in transformed and not ready:
            pending.append((node, True))
            pending.extend((arg, False) for arg in reversed(node.args))
            continue
        if node in transformed:
            value = Tensor(node.op, TensorType(root.shape, node.dtype),
                           tuple(result[arg] for arg in node.args), node.attrs, source=node.source)
        elif prod(node.shape) == 1 and prod(root.shape) != 1:
            value = node if not node.shape else node.reshape(())
        else:
            # Broadcast in the original coordinates before applying the linear
            # demand. Reshaping the smaller leaf alone changes repeated values.
            value = node if node.shape == source.shape else node.broadcast_to(source.shape)
            value = value.reshape(root.shape)
        result[node] = value
    value = result[source]
    return replace(value, source=value.source.merge(root.source)), visited


def propagate_reshapes(kernel):
    """Expose vector arithmetic without changing element order or shared work."""
    from .layout_transforms import _propagate_regions
    return _propagate_regions(kernel, 'reshape', _region)
