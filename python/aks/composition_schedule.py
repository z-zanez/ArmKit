"""Default independent-stage parallelism without changing numerical contracts."""
from dataclasses import replace
import math


def independent_reduction_schedule(kernel, schedule, *, compiler, target, backend, workers):
    """Partition complete reductions across independent output coordinates."""
    from .partition import POINTWISE, _grain
    if (workers < 2 or schedule.threads != 1 or schedule.matrix_engine != 'sve'
            or not target.sve_bits):
        return schedule
    reductions = {'sum', 'min', 'max', 'argmin', 'argmax'}
    allowed = (POINTWISE - {'after'}) | reductions | {'input', 'constant', 'arange', 'index', 'transpose', 'reshape'}
    if (not any(n.op in reductions for n in kernel.nodes)
            or any(n.op not in allowed for n in kernel.nodes)):
        return schedule
    shape = kernel.outputs[0].shape
    if not shape or not all(shape) or any(n.shape != shape for n in kernel.outputs):
        return schedule
    # A wide NUMA allocation is an upper bound. Smaller row groups can
    # amortize dispatch even when the entire allocation cannot.
    work = max(math.prod(n.shape) for n in kernel.nodes)
    affordable = work // (512 * (target.sve_bits // 32))
    if affordable < workers:
        # For a partial team, also amortize the full-pool submission overhead.
        # On LX2, 2- and 8-worker row plans can lose despite faster native code.
        if affordable < 16 or len(shape) < 2:
            return schedule
        workers = 1 << (affordable.bit_length() - 1)
    grains = []
    try:
        for axis in range(len(shape)):
            try:
                grains.append(math.lcm(*(_grain(n, axis) for n in kernel.outputs)))
            except NotImplementedError:
                grains.append(None)
    finally:
        _grain.cache_clear()

    def width(axis, budget):
        grain = grains[axis]
        if grain is None:
            return 0
        extent = ((shape[axis] + budget * grain - 1) // (budget * grain)) * grain
        return extent if extent < shape[axis] else 0

    proposals = []
    for axis in range(len(shape)):
        proposal = [0] * len(shape)
        proposal[axis] = width(axis, workers)
        proposals.append(tuple(proposal))
    mixed, budget = [], workers
    for axis, size in enumerate(shape):
        extent = width(axis, budget)
        mixed.append(extent)
        budget //= (size + extent - 1) // extent if extent else 1
    proposals.append(tuple(mixed))

    def rank(proposal):
        extents = tuple(w or s for w, s in zip(proposal, shape))
        count = math.prod((s + w - 1) // w for s, w in zip(shape, extents))
        return (-count, sum(extents), proposal)

    for proposal in sorted(set(proposals), key=rank):
        if not any(proposal):
            continue
        candidate = replace(schedule, threads=workers, task_shape=proposal, task_policy='static')
        try:
            estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
        except (ValueError, NotImplementedError):
            continue
        if estimate.workspace_bytes <= 1 << 30:
            return candidate
    return schedule


def default_stage_parallelism(stages, *, compiler, target, backend, workers,
                              automatic_matrix, automatic_vector):
    """Use the same pool policy as standalone kernels, only for implicit schedules."""
    from .auto_schedule import _default_parallel_schedule
    if workers is None or workers < 2:
        return stages
    result = []
    for stage in stages:
        schedule = stage.schedule
        automatic = automatic_matrix if schedule.matrix_engine == 'sme' else automatic_vector
        if automatic:
            selected = _default_parallel_schedule(stage.kernel, schedule, compiler=compiler,
                target=target, backend=backend, workers=workers)
            # KernelGroup uses either a serial member or the entire shared pool.
            if selected.threads in (1, workers):
                schedule = selected
        result.append(stage if schedule == stage.schedule else replace(stage, schedule=schedule))
    return tuple(result)
