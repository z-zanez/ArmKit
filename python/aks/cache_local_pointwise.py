"""Small single-stream SVE prefixes bounded by the host's private L1 cache."""
from dataclasses import replace
from functools import lru_cache
import math

from .pointwise_groups import eligible


@lru_cache(maxsize=16)
def local_l1(cpus):
    from .topology import CpuTopology
    caches = CpuTopology.discover(cpus).cache_hierarchy()
    values = []
    for cpu in cpus:
        found = [c for c in caches if c.level == 1 and c.kind in ('Data', 'Unified')
                 and cpu in c.shared_cpus]
        if len(found) != 1 or len(found[0].shared_cpus) != 1 or not found[0].size_bytes:
            return None
        values.append(found[0].size_bytes)
    return min(values, default=None)


def select(kernel, schedule, target, backend, cache_bytes):
    if (backend not in ('c', 'llvm') or not cache_bytes or not target.sve_bits or schedule is None
            or schedule.matrix_engine != 'sve' or schedule.math_mode != 'strict'
            or schedule.threads != 1 or schedule.vector_loop != 'masked' or not eligible(kernel)):
        return schedule
    lanes = target.sve_bits // 32
    shape = kernel.outputs[0].shape
    streams = [n for n in kernel.inputs if n.shape and math.prod(n.shape) > 1]
    if (schedule.tile != (1, lanes, 1) or len(streams) != 1 or streams[0].shape != shape
            or shape[-1] < 8 * lanes or math.prod(shape) * 8 > cache_bytes // 2):
        return schedule
    return replace(schedule, tile=(1, 4 * lanes, 1), vector_loop='split-full')


def select_schedule(kernel, schedule, target, backend):
    from .resources import current_resources
    if current_resources() is not None:
        # ExecutionResources currently describes L2, not private L1 capacity.
        return schedule
    import os
    from .target import Target
    if backend not in ('c', 'llvm') or not hasattr(os, 'sched_getaffinity') or not eligible(kernel):
        return schedule
    try:
        if target != Target.host():
            return schedule
        cache_bytes = local_l1(tuple(sorted(os.sched_getaffinity(0))))
    except (OSError, RuntimeError, ValueError):
        return schedule
    return select(kernel, schedule, target, backend, cache_bytes)


def uses_split(kernel, schedule, lanes):
    """Keep a one-vector gather alternative beside a full contiguous prefix."""
    if (schedule.matrix_engine != 'sve' or schedule.math_mode != 'strict'
            or schedule.threads != 1 or schedule.vector_loop != 'split-full'
            or schedule.tile != (1, 4 * lanes, 1) or not eligible(kernel)):
        return False
    shape = kernel.outputs[0].shape
    streams = [n for n in kernel.inputs if n.shape and math.prod(n.shape) > 1]
    return len(streams) == 1 and streams[0].shape == shape and shape[-1] >= 8 * lanes
