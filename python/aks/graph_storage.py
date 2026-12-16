"""Reuse graph scratch only across dependency-proven disjoint lifetimes."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class _Lifetime:
    kind: str
    index: int
    size: int
    start: int
    ends: int


def reuse_graph_storage(layout, calls, private_sizes, *, compact_storage=True):
    """Place shared data versions and private calls without adding graph edges.

    A shared version lives from its producer through every consumer. A private
    block lives for its complete call. Topological order alone is not a proof:
    all ends of one block must be strict ancestors of the other's start.
    """
    if not layout.groups:
        return layout
    plan = layout.dependencies
    nodes = {node: i for i, node in enumerate(layout.nodes)}
    parents = [[] for _ in range(plan.count)]
    for edge in plan.edges:
        parents[edge.target].append(edge.source)
    ancestors = [0] * plan.count
    ordered = [node for stage in plan.stages for node in stage]
    rank = {node: i for i, node in enumerate(ordered)}
    for node in ordered:
        for parent in parents[node]:
            ancestors[node] |= (1 << parent) | ancestors[parent]
    blocks = []
    for i, group in enumerate(layout.groups):
        ends = 0
        for call, _ in group.consumers:
            ends |= 1 << nodes['call', call]
        blocks.append(_Lifetime('prepare', i, group.size, nodes['prepare', i], ends))
    for i, size in enumerate(private_sizes):
        if size:
            node = nodes['call', i]
            blocks.append(_Lifetime('call', i, size, node, 1 << node))

    def disjoint(a, b):
        return (a.ends & ancestors[b.start] == a.ends or
                b.ends & ancestors[a.start] == b.ends)

    placements, assigned, capacity = {}, [], 0
    for block in sorted(blocks, key=lambda b: (rank[b.start], -b.size, b.kind, b.index)):
        occupied = sorted((offset, offset + other.size) for other, offset in assigned
                          if not disjoint(block, other))
        offset = 0
        for start, stop in occupied:
            if offset + block.size <= start:
                break
            if offset < stop:
                offset = (stop + 63) // 64 * 64
        placements[block.kind, block.index] = offset
        assigned.append((block, offset))
        capacity = max(capacity, (offset + block.size + 63) // 64 * 64)
    compacted = False
    if compact_storage and 3 <= len(blocks) <= 128:
        from .storage_placement import compact_offsets
        sizes = {i: (block.size + 63) // 64 * 64 for i, block in enumerate(blocks)}
        adjacent = {i: set() for i in sizes}
        for i, block in enumerate(blocks):
            for j, other in enumerate(blocks[:i]):
                if not disjoint(block, other):
                    adjacent[i].add(j)
                    adjacent[j].add(i)
        original = {i: placements[block.kind, block.index] for i, block in enumerate(blocks)}
        offsets = compact_offsets(sizes, adjacent, original)
        extent = max((offsets[i] + sizes[i] for i in sizes), default=0)
        if extent < capacity:
            placements = {(block.kind, block.index): offsets[i] for i, block in enumerate(blocks)}
            capacity, compacted = extent, True
    if capacity >= layout.workspace_bytes:
        return layout

    groups = tuple(replace(g, offset=placements['prepare', i]) for i, g in enumerate(layout.groups))
    shared = {(call, region): group for group in groups for call, region in group.consumers}
    private, mappings = [], []
    for i, old in enumerate(layout.private_offsets):
        new = None if old is None else placements.get(('call', i), 0)
        private.append(new)
        mapping = layout.private_mappings[i] if layout.private_mappings else None
        if mapping is None:
            mappings.append(None)
            continue
        shared_bases = {calls[i].regions[r].buffer: g.offset
                        for (c, r), g in shared.items() if c == i}
        nonempty = {base for base, size, _ in calls[i].allocations if size}
        mappings.append(tuple((base, shared_bases[base] if base in shared_bases else
                               (0 if base not in nonempty else address - old + new))
                              for base, address in mapping))
    return replace(layout, groups=groups, private_offsets=tuple(private),
                   private_mappings=tuple(mappings) if layout.private_mappings else (),
                   workspace_bytes=capacity, storage_reuse=True, storage_compaction=compacted)
