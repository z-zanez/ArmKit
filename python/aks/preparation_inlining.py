"""Contract shared producers into an already-ordered first consumer."""

from dataclasses import replace

from .graph import _dependency_plan


def inline_ordered_preparations(layout):
    """Return an internal candidate, without ordering independent consumers.

    The input is an epoch/effect-checked preparation layout. A producer may
    move into its source call only when that call already precedes every other
    consumer, and all producer prerequisites already precede the source call.
    Existing storage placement is retained: delaying production shortens its
    lifetime, and contraction preserves every original call-to-call order.
    Profitability is separate; this may sacrifice useful preparation overlap.
    """
    if layout.inline_preparations or not layout.groups:
        return layout
    ids = {node: i for i, node in enumerate(layout.nodes)}
    parents = [[] for _ in layout.nodes]
    for edge in layout.dependencies.edges:
        parents[edge.target].append(edge.source)
    ancestors = [set() for _ in layout.nodes]
    for stage in layout.dependencies.stages:
        for node in stage:
            for parent in parents[node]:
                ancestors[node].update((parent, *ancestors[parent]))
    replacements, selected = {}, []
    for index, group in enumerate(layout.groups):
        consumers = {call for call, _ in group.consumers}
        # Hoisted single-use work is an overlap candidate, not shared reuse.
        if len(consumers) < 2 or group.source not in group.consumers:
            continue
        source = ids['call', group.source[0]]
        producer = ids['prepare', index]
        if (any(source not in ancestors[ids['call', call]]
                for call in consumers if call != group.source[0])
                or not set(parents[producer]) <= ancestors[source]):
            continue
        replacements[producer] = source
        selected.append(index)
    if not selected:
        return layout
    retained = [i for i in range(len(layout.nodes)) if i not in replacements]
    remap = {old: new for new, old in enumerate(retained)}
    edges = {}
    for edge in layout.dependencies.edges:
        source = remap[replacements.get(edge.source, edge.source)]
        target = remap[replacements.get(edge.target, edge.target)]
        if source != target:
            edges.setdefault((source, target), set()).update(edge.reasons)
    return replace(layout, nodes=tuple(layout.nodes[i] for i in retained),
                   dependencies=_dependency_plan(len(retained), edges),
                   inline_preparations=tuple(selected))
