"""Reuse finished owner-local scalar preparation scratch during computation."""


def compact(records, offsets, extent, compute_bytes, domain_axes):
    """Move one scalar result to the shared tail; its scratch dies before compute.

    Each owner invokes this producer exactly once. Its final scalar is stored
    in its first aligned cache line; all remaining producer storage is dead
    before the domain adapter begins computation. Retain that line and borrow
    the following compute workspace. Other producers keep disjoint storage.
    """
    if not domain_axes:
        return offsets, extent, False
    candidates = [r for r in records if not r.duplicate and r.scalar_index is not None
                  and r.scalar_program is not None and not r.iteration
                  and tuple(r.axes) == tuple(domain_axes)
                  and 64 < r.bytes <= compute_bytes + 64]
    if not candidates:
        return offsets, extent, False
    chosen = max(candidates, key=lambda r: r.bytes)
    start = offsets[chosen.base]
    end = start + chosen.bytes
    if end > extent:
        raise ValueError('scalar preparation exceeds shared storage')
    result = {}
    for original, offset in offsets.items():
        if offset == start:
            result[original] = extent - chosen.bytes
        elif start < offset < end:
            raise ValueError('scalar preparation aliases another producer')
        else:
            result[original] = offset - chosen.bytes if offset >= end else offset
    return result, extent - chosen.bytes + 64, True
