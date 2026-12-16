"""Bounded address compaction over an already-proven interference graph."""


def compact_offsets(sizes, adjacent, original, *, fixed=()):
    """Keep ties and fixed bases; accept only a strictly smaller byte extent.

    The caller owns liveness and effect proofs. No edge, instruction or
    execution order changes here. Three deterministic greedy orders bound
    compilation work; large graphs retain the existing placement.
    """
    active = {i for i, size in sizes.items() if size}
    fixed = active.intersection(fixed)
    movable = active - fixed
    if not 3 <= len(movable) <= 128 or len(active) > 256:
        return original
    extent = lambda offsets: max((offsets[i] + sizes[i] for i in active), default=0)
    best, capacity = original, extent(original)
    lower_bound = max(max(sizes.values(), default=0),
                      max((sizes[i] + sizes[j] for i in active for j in adjacent[i]
                           if j in active and i < j), default=0),
                      max((original[i] + sizes[i] for i in fixed), default=0))
    if capacity <= lower_bound:
        return original
    orders = (
        sorted(movable, key=lambda i: (-len(adjacent[i] & active), -sizes[i], i)),
        sorted(movable, key=lambda i: (-sum(sizes[j] for j in adjacent[i] & active), -sizes[i], i)),
        sorted(movable),
    )
    seen = set()
    for order in orders:
        key = tuple(order)
        if key in seen:
            continue
        seen.add(key)
        offsets = {i: original[i] for i in fixed}
        for i in order:
            position = 0
            occupied = sorted((offsets[j], offsets[j] + sizes[j]) for j in adjacent[i]
                              if j in offsets and sizes[j])
            for start, stop in occupied:
                if position + sizes[i] <= start:
                    break
                if position < stop:
                    position = (stop + 63) // 64 * 64
            if position + sizes[i] >= capacity:
                break
            offsets[i] = position
        else:
            candidate = {**original, **offsets}
            size = extent(candidate)
            if size < capacity:
                best, capacity = candidate, size
                if capacity <= lower_bound:
                    break
    return best
