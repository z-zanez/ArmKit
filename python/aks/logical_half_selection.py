"""Refine half-precision tile choices using bounded lowered execution work."""
from fractions import Fraction


def execution_score(plan, *, upper=True):
    """Return total and matrix work per active worker, not hardware cycles."""
    tasks, workers = plan['compute_tasks'], plan['workers']
    operations = plan['lowered_work']['operations']
    if not tasks or not workers or operations is None:
        return None
    if not any(name.startswith('arm_mopa_') for name in operations):
        return None
    work = matrix = 0
    for name, count in operations.items():
        if not name.startswith('arm_'):
            continue
        value = count['upper' if upper else 'lower']
        if value is None:
            return None
        work += value
        if name.startswith('arm_mopa_'):
            matrix += value
    if not work:
        return None
    active = min(tasks, workers)
    return Fraction(work, active), Fraction(matrix, active)


def select(function, ranked, anchor, *, alternatives=()):
    """Require separated work bounds within the anchor's storage envelope."""
    from .frontend import FrontendError
    from .logical_tile_plans import _inspect_execution
    if anchor is None:
        return None, False
    candidates = list(ranked[:4])
    if all(row[1] != anchor[1] for row in candidates):
        candidates.append(anchor)
    records, floors, complete = {}, {}, True
    anchor_floor = None
    for source_score, key, tiles, arguments, grid, traced in candidates:
        try:
            plan = _inspect_execution(function, arguments, grid, _traced=traced)
            score = execution_score(plan)
            if key == anchor[1]:
                anchor_floor = execution_score(plan, upper=False)
        except (ValueError, TypeError, NotImplementedError, FrontendError):
            complete = False
            continue
        if score is not None:
            records[key] = (score, plan['active_worker_workspace_bytes'], source_score, key, tiles)
            floors[key] = execution_score(plan, upper=False)
    baseline = records.get(anchor[1])
    if baseline is None or anchor_floor is None:
        return None, complete
    choices = [row for row in records.values()
               if (row[3] == anchor[1] or
                   all(new <= old for new, old in zip(row[0], anchor_floor)))
               and row[1] <= baseline[1]
               and row[1] <= function.resources.cache_bytes * 3 // 4]
    if not choices:
        return None, complete
    preceding = min(choices, key=lambda row: row[:4])
    floor = floors[preceding[3]]
    if floor is None:
        return preceding[4], complete
    admitted = [preceding]
    # Extra geometry must improve the preceding winner's work. Retain the
    # original storage envelope: a smaller allocation is not itself faster.
    for source_score, key, tiles, arguments, grid, traced in alternatives[:4]:
        if key in records:
            continue
        try:
            plan = _inspect_execution(function, arguments, grid, _traced=traced)
            score = execution_score(plan)
        except (ValueError, TypeError, NotImplementedError, FrontendError):
            complete = False
            continue
        workspace = plan['active_worker_workspace_bytes']
        if (score is not None and all(new <= old for new, old in zip(score, floor))
                and workspace <= baseline[1]
                and workspace <= function.resources.cache_bytes * 3 // 4):
            admitted.append((score, workspace, source_score, key, tiles))
    return min(admitted, key=lambda row: row[:4])[4], complete
