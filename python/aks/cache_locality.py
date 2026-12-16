"""Compile-time private-cache budgets for serial matrix traversal."""
from functools import lru_cache


def padded_output(tile, shape):
    m, n = shape[:2]
    rows, cols = tile[:2]
    return ((m + rows - 1) // rows) * rows * ((n + cols - 1) // cols) * cols


def fp32_preparation(seed, shape, lanes, cache_bytes, *, serial_grid, allow_panels):
    """Choose packing independently of register tiling, then inspect the final plan."""
    m, n, k = shape
    balanced = (2 * lanes, 2 * lanes, seed[2])
    original = padded_output(seed, shape)
    extra = padded_output(balanced, shape) - original
    basic = balanced
    if extra > 0:
        if not cache_bytes or 4 * k * n <= cache_bytes or min(m, n, k) < 4 * lanes:
            basic = None
        elif extra * (lanes // 2) > original:
            basic = seed
    full = fp32_grid(basic, shape, lanes, cache_bytes) if serial_grid and basic is not None else basic
    depth = row_panel_depth(full or seed, shape, lanes, cache_bytes) if serial_grid and allow_panels else 0
    return basic, (4 * lanes, lanes, seed[2]) if depth else full, depth


def fp32_grid(tile, shape, lanes, cache_bytes):
    """Reduce RHS rescans only while a taller full-K tile fits private L2."""
    if not cache_bytes or cache_bytes <= 0:
        return tile
    m, n, k = shape
    rows, columns = 4 * lanes, lanes
    if m < rows or n < columns:
        return tile
    rhs_bytes = 4 * k * n
    # The packed A panel is reused over successive output columns. B is
    # consumed once in order; budget half its span for streaming occupancy.
    active_bytes = 4 * k * (rows + (columns + 1) // 2) + 4 * rows * columns
    if rhs_bytes <= cache_bytes or active_bytes > cache_bytes:
        return tile
    if padded_output((rows, columns), shape) > padded_output(tile, shape):
        return tile
    return rows, columns, tile[2]


def row_panel_depth(tile, shape, lanes, cache_bytes):
    """Fit the reused A panel in private L2 when a full-K tall grid no longer fits."""
    if not cache_bytes or cache_bytes < 1 or lanes <= 0:
        return 0
    m, n, k = shape
    rows, cols = 4 * lanes, lanes
    if (m < 2 * rows
            or 4 * k * (rows + (cols + 1) // 2) + 4 * rows * cols <= cache_bytes):
        return 0
    # Reserve half of L2 for the streaming RHS and current output slices.
    # Spread the reduction over the minimum number of intervals so a short
    # final interval does not incur the traffic of a nearly empty pass.
    limit = (cache_bytes // 2) // (4 * rows * lanes) * lanes
    if limit < 4 * lanes or limit >= k:
        return 0
    intervals = (k + limit - 1) // limit
    depth = (k + intervals * lanes - 1) // (intervals * lanes) * lanes
    if 4 * depth * n < 2 * cache_bytes:
        return 0
    previous = padded_output(tile, shape)
    extra = padded_output((rows, cols), shape) - previous
    return depth if extra * lanes <= previous else 0


def output_group(tile, shape, cache_bytes):
    if cache_bytes is None or cache_bytes <= 0 or min(shape) <= 0:
        return ()
    bm, bn, _ = tile
    counts = ((shape[0] + bm - 1) // bm, (shape[1] + bn - 1) // bn)
    padded_k = (shape[2] + 1) // 2 * 2
    budget = cache_bytes // 2
    if 2 * padded_k * (counts[0] * bm + counts[1] * bn) <= budget:
        return ()

    def powers(count):
        value = 2
        while value <= count:
            yield value
            value *= 2

    def footprint(gm, gn):
        return 2 * padded_k * (bm * gm + bn * gn) + 4 * bm * bn * gm * gn

    candidates = [(gm, gn) for gm in powers(counts[0]) for gn in powers(counts[1])
                  if footprint(gm, gn) <= budget]
    return max(candidates, key=lambda g: (g[0] * g[1], -abs(g[0] - g[1])), default=())


@lru_cache(maxsize=16)
def _private_l2_for_affinity(cpus):
    from .topology import CpuTopology
    try:
        caches = CpuTopology.discover(cpus).cache_hierarchy()
    except (OSError, ValueError, RuntimeError):
        return None
    per_cpu = []
    for cpu in cpus:
        found = [c for c in caches if c.level == 2 and cpu in c.shared_cpus
                 and c.kind in ('Data', 'Unified')]
        if len(found) != 1 or len(found[0].shared_cpus) != 1 or not found[0].size_bytes:
            return None
        per_cpu.append(found[0].size_bytes)
    return min(per_cpu, default=None)


def private_l2_bytes(target):
    """Never infer a remote target's cache from the compiler host."""
    from .resources import current_resources
    resources = current_resources()
    if resources is not None:
        return resources.cache_bytes if resources.target == target else None
    import os
    from .target import Target
    if not target.triple.startswith('aarch64') or not hasattr(os, 'sched_getaffinity'):
        return None
    try:
        if target != Target.host():
            return None
        cpus = tuple(sorted(os.sched_getaffinity(0)))
    except (OSError, RuntimeError):
        return None
    return _private_l2_for_affinity(cpus) if cpus else None
