"""Grid allocation accounting and conservative runtime bookkeeping reserves."""

import ctypes
from dataclasses import dataclass
import math
import os


@dataclass(frozen=True)
class GridPlanningBudget:
    """Per-candidate allocation constraints, not cache or latency estimates.

    Memory reports retain their full output payload for replay validation;
    caller-owned results are discounted only when testing this budget.
    """
    total_bytes: int
    workspace_bytes: int | None = None
    caller_outputs: bool = False

    def __post_init__(self):
        if type(self.total_bytes) is not int or self.total_bytes < 0:
            raise ValueError('planning allocation budget must be nonnegative')
        if self.workspace_bytes is not None and (type(self.workspace_bytes) is not int or self.workspace_bytes < 0):
            raise ValueError('planning workspace capacity must be nonnegative')
        if type(self.caller_outputs) is not bool:
            raise TypeError('planning output ownership must be boolean')

    def rejection(self, memory, *, total_limit=None):
        if self.workspace_bytes is not None and memory.workspace_bytes > self.workspace_bytes:
            return 'caller workspace capacity'
        scratch = memory.workspace_bytes if self.workspace_bytes is None else self.workspace_bytes
        total = scratch + memory.bookkeeping_bytes + (0 if self.caller_outputs else memory.output_bytes)
        limit=self.total_bytes if total_limit is None else min(self.total_bytes,total_limit)
        return 'whole-launch memory budget' if total > limit else None

    def to_dict(self):
        from dataclasses import asdict
        return asdict(self)


def tuning_planning_budget(limit, *, workspace_capacity=None, caller_outputs=False, owned_output_bytes=0):
    """Keep the preceding unconstrained planner and its cache identities intact."""
    available = limit - owned_output_bytes
    if available < 0:
        raise ValueError('framework result allocation exceeds search budget')
    if available >= 512 << 20 and (workspace_capacity is None or workspace_capacity >= 512 << 20):
        return None
    return GridPlanningBudget(available, workspace_capacity, caller_outputs)


@dataclass(frozen=True)
class GridStorage:
    bounded: bool
    workers: int
    slot_workspace: bool = False


@dataclass(frozen=True)
class GridMemoryEstimate:
    workspace_bytes: int
    output_bytes: int
    bookkeeping_bytes: int
    storage: str
    program_count: int
    reserved_programs: int

    @property
    def total_bytes(self):
        return self.workspace_bytes + self.output_bytes + self.bookkeeping_bytes


def bounded_grid(handle):
    # The invocation-bound extension also guarantees bounded scheduler storage.
    # Older grid-create libraries may still expand all native program tasks.
    return all(hasattr(handle, name) for name in ('aks_grid_create', 'aks_pool_run_grid_bound'))


def pool_storage(pool):
    return GridStorage(bounded_grid(pool._handle), len(pool.cpus),
                       slot_grid(pool._handle))


def slot_grid(handle):
    return bounded_grid(handle) and hasattr(handle, 'aks_grid_create_slots')


def source_storage(function, count):
    pool = getattr(function, 'pool', None)
    if pool is not None: return pool_storage(pool)
    if function is None: return GridStorage(False, 0)
    resources = getattr(function, 'resources', None)
    if resources is not None: return GridStorage(True, resources.workers, True)
    workers = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    # A source function without a pool lazily builds the current implementation.
    return GridStorage(True, min(count, workers), True)


def workspace_slots(compiled, storage=None):
    count = math.prod(compiled.grid)
    storage = source_storage(compiled.function, count) if storage is None else storage
    workers = compiled._workers if compiled._workers is not None else storage.workers
    return min(count, workers) if storage.slot_workspace else count


def workspace_bytes(compiled, storage=None):
    if getattr(compiled, '_shared', None) is not None:
        slots = workspace_slots(compiled, storage)
        return compiled._shared.workspace_bytes(slots)
    return ((compiled.core.workspace_bytes + 63) // 64 * 64) * workspace_slots(compiled, storage)


def estimate_grid(compiled, *, outputs=None, storage=None):
    count = math.prod(compiled.grid)
    storage = source_storage(compiled.function, count) if storage is None else storage
    if compiled._workers is not None:
        storage = GridStorage(storage.bounded, compiled._workers, storage.slot_workspace)
    stages = getattr(compiled.core, 'stage_count', None)
    if stages is None: stages = len(compiled.core.stage_schedules)
    executable = getattr(compiled.core, 'executable', None)
    if getattr(executable, '_preparation', None) is not None:
        stages = len(executable._preparation.plan.tasks)
    # Preserve the existing per-program reserve for old pools. Bounded pools
    # retain a template plus at most one active slot per worker; small grids
    # keep the full conservative reserve rather than introducing a budget cliff.
    reserved = min(count, storage.workers + 1) if storage.bounded else count
    bookkeeping = reserved * (1024 * stages + 64 * len(compiled.grid))
    if getattr(compiled, '_shared', None) is not None:
        groups = {}
        for read in compiled._shared.lowering.reads:
            groups[read.grid] = groups.get(read.grid, 0) + 1
        for shape, producers in groups.items():
            active = min(math.prod(shape), storage.workers + 1)
            bookkeeping += active * (1024 * producers + 64 * len(shape))
    output = (count * sum(math.prod(n.shape) * n.dtype.itemsize
                        for n in compiled.kernel.outputs) if outputs is None else 0)
    return GridMemoryEstimate(workspace_bytes(compiled, storage), output, bookkeeping,
                              'bounded' if storage.bounded else 'expanded', count, reserved)


def estimate_shared_grid(compiled, plan, *, storage=None):
    """Preview a shared candidate with the same complete-call allocation rules."""
    from types import SimpleNamespace
    from .grid_shared_artifact import SharedPackingArtifact
    preview = SimpleNamespace(core=compiled.core, kernel=compiled.kernel, grid=compiled.grid,
        function=compiled.function, _workers=compiled._workers,
        _shared=SharedPackingArtifact(plan, (), None))
    return estimate_grid(preview, storage=storage)


def check_load_budget(compiled, pool, library, workers):
    """Check before worker creation; probe code only if legacy reserves fail."""
    if pool is not None:
        compiled._check_budget(outputs=(), storage=pool_storage(pool))
        return
    try:
        compiled._check_budget(outputs=(), storage=GridStorage(False, workers))
    except ValueError as legacy_error:
        compiled._check_budget(outputs=(), storage=GridStorage(True, workers, True))
        # Bundle hashes/platforms were validated by FunctionBundle. This loads
        # trusted runtime code but neither creates workers nor runs a kernel.
        try:
            handle = ctypes.CDLL(str(library))
            supported = bounded_grid(handle)
        except OSError:
            supported = False
        if not supported: raise legacy_error
        compiled._check_budget(outputs=(), storage=GridStorage(True, workers,
            slot_grid(handle)))
