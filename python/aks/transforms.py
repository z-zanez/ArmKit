"""Semantics-preserving DAG canonicalization shared by all code generators."""

import json

from .ir import Kernel, Tensor
from .types import serialize_value
from .diagnostics import EMPTY_SOURCE


def common_subexpressions(kernel):
    from .layout_transforms import propagate_transposes
    from .view_demand import propagate_slices, propagate_storage_casts
    from .reshape_propagation import propagate_reshapes
    canonical = _common_subexpressions(kernel)
    propagated = propagate_transposes(propagate_slices(propagate_reshapes(propagate_storage_casts(canonical))))
    return canonical if propagated is canonical else _common_subexpressions(propagated)


def _common_subexpressions(kernel):
    table, mapping, sources = {}, {}, {}
    from .access_analysis import AccessAnalysis
    access = AccessAnalysis() if any(n.op in {'transpose', 'index'} for n in kernel.nodes) else None
    for node in kernel.nodes:
        args = tuple(mapping[a] for a in node.args)
        # Preserve typed arithmetic exactly; only input addresses are normalized.
        key = (node.op, node.type, args, json.dumps(serialize_value(dict(node.attrs)), sort_keys=True))
        view = access.view(node) if access is not None else None
        if view is not None:
            leaf = (view.leaf.type, view.leaf.attrs)
            key = ('affine-input-view', node.type, leaf, view.origin,
                   tuple(view.stride(axis) for axis in range(len(node.shape))))
        if node.op.startswith('memory_'):
            key = (key, node)
        if key not in table:
            table[key] = node
        mapping[node] = table[key]
        canonical = table[key]
        sources[canonical] = sources.get(canonical, EMPTY_SOURCE).merge(node.source)
    if len(table) == len(kernel.nodes):
        return kernel
    annotated = {}
    for node in table.values():
        args = tuple(annotated[mapping[a]] for a in node.args)
        # IR nodes and provenance are immutable. Retain unchanged subgraphs;
        # only redirected operands or merged source locations require a copy.
        annotated[node] = (node if args == node.args and sources[node] == node.source else
                           Tensor(node.op, node.type, args, node.attrs, source=sources[node]))
    return Kernel(kernel.name, tuple(annotated[mapping[node]] for node in kernel.outputs), locations=kernel.locations)
