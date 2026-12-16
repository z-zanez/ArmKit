"""Bounded multi-consumer affine demand propagation for pure producers."""
import math

from .access_analysis import AccessAnalysis
from .layout_transforms import _rewrite_regions
from .view_demand import _analyze_region


def propagate_shared_slices(kernel):
    """Rematerialize demands only when all uses close and no node does more work.

    The element-count bound is a work proof, not a physical latency model.
    Effects, reductions and unknown transformations retain their prior boundary.
    """
    candidates = [node for node in kernel.nodes if node.op == 'index']
    if not candidates or len(candidates) > 64:
        return kernel
    users = {node: set() for node in kernel.nodes}
    for node in kernel.nodes:
        for arg in node.args:
            users[arg].add(node)
    access, outputs = AccessAnalysis(), set(kernel.outputs)
    regions = {}
    for root in candidates:
        if access.view(root) is None:
            region = _analyze_region(root, users, outputs, access, shared=True)
            if region is not None:
                regions[root] = region
    if not regions or sum(len(r.visited) for r in regions.values()) > 4096:
        return kernel

    # Removing one proposal can leave another producer live. Recheck closure
    # until every retained proposal has a complete set of rewritten uses.
    while regions:
        private, visited, retained, demands = set(), set(), set(), {}
        for region in regions.values():
            private.update(region.private)
            visited.update(region.visited)
            retained.update(region.retained)
            for node, signature in region.demands:
                demands.setdefault(node, set()).add(signature)
        invalid = private & (outputs | retained)
        invalid.update(node for node in private if not users[node] <= visited)
        invalid.update(node for node, requests in demands.items()
                       if sum(math.prod(shape) for shape, _ in requests) > math.prod(node.shape))
        rejected = {root for root, region in regions.items() if region.private & invalid}
        if not rejected:
            break
        regions = {root: region for root, region in regions.items() if root not in rejected}
    if not regions:
        return kernel
    from .transforms import _common_subexpressions
    return _common_subexpressions(_rewrite_regions(kernel, {root: r.result for root, r in regions.items()}))
