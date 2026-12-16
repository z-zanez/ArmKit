"""Bounded owner groups reuse immutable operands without a global barrier."""
from dataclasses import replace
import math


def _select_count(domains, workers, extent, limit, admissible):
    """Rank a feasible prefix without enumerating the offline worker budget.

    Above one owner per worker, fewer partitions never increase scratch,
    preparation work or whole-launch storage. Resource admission is a prefix.
    """
    first = max(2, (workers + domains - 1) // domains)
    if first > limit or not admissible(first):
        return None
    low, high = first, limit
    while low < high:
        middle = (low + high + 1) // 2
        if admissible(middle):
            low = middle
        else:
            high = middle - 1
    choices = []
    for waves in range((domains * first + workers - 1) // workers,
                       (domains * low + workers - 1) // workers + 1):
        begin = max(first, ((waves - 1) * workers) // domains + 1)
        end = min(low, (waves * workers) // domains)
        if begin > end:
            continue
        per_owner = (extent + end - 1) // end
        count = max(begin, (extent + per_owner - 1) // per_owner)
        choices.append((waves * per_owner, waves, count))
    return min(choices)[2]


def partition(plan, axis, parts):
    if (plan is None or not plan.domain_axes or plan.shared_bytes or plan.domain_partition
            or type(axis) is not int or not 0 <= axis < len(plan.grid)
            or type(parts) is not int or not 2 <= parts <= plan.grid[axis] // 2
            or axis in plan.domain_axes or any(axis in r.axes for r in plan.reads)
            or math.prod(plan.grid[a] for a in plan.domain_axes) * parts > 2147483647):
        raise ValueError('invalid owner partition')
    return replace(plan, domain_partition=(axis, parts))


def lower(kernel, schedule, target, grid, *, workers, assess, resident_products=False):
    """Partition a reusable output axis when no admitted owner-local plan exists."""
    if (kernel is None or target is None or target.sve_bits != 512 or target.sme_bits != 512
            or type(workers) is not int or workers < 1 or schedule is None
            or schedule.matrix_engine != 'sme' or schedule.threads != 1):
        return None
    from .arm_pipeline import plan_arm_request
    from .grid_shared_domain import common_axes
    from .grid_shared_packing import lower as shared_lower, plan as read_plan
    _, block, _ = plan_arm_request(kernel, schedule, target)
    reads = read_plan(block.kernel, grid, floating=True)
    if not reads or any(r.value.dtype.value not in {'f32', 'f16', 'bf16', 'i8'} for r in reads):
        return None
    common = common_axes(grid, reads, 1, minimum=1)
    if not common:
        return None
    domains = math.prod(grid[a] for a in common)
    if domains >= 2 * workers:
        return None
    used = {a for read in reads for a in read.axes}
    axes = [a for a in range(len(grid)) if a not in used and grid[a] >= 4]
    if not axes:
        return None
    axis = max(axes, key=lambda a: grid[a])
    parts = min((2 * workers + domains - 1) // domains, grid[axis] // 2)
    if parts < 2:
        return None
    before = shared_lower(kernel, schedule, target, grid, domain_axes=common,
                          _resident_products=resident_products)
    if before is None:
        return None
    count = _select_count(domains, workers, grid[axis], parts,
        lambda value: assess(partition(before, axis, value))['selected'])
    if count is not None:
        candidate = partition(before, axis, count)
        if assess(candidate)['selected']:
            return candidate
    return partition(before, axis, parts)
