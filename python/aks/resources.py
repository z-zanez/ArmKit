"""Execution-machine budgets shared by JIT and metadata-only compilation."""
from dataclasses import dataclass, field
from contextlib import contextmanager
from contextvars import ContextVar

from .target import Target

_COMPILATION_RESOURCES = ContextVar('aks_compilation_resources', default=None)


def current_resources():
    return _COMPILATION_RESOURCES.get()


def resources_from_metadata(metadata):
    data = metadata.get('execution_resources')
    if data is None:
        return None
    if type(data) is not dict or set(data) != {'target', 'workers', 'cache_bytes'}:
        raise ValueError('invalid execution resource metadata')
    return ExecutionResources(Target(**data['target']), data['workers'], data['cache_bytes'])


@contextmanager
def compilation_resources(resources):
    token = _COMPILATION_RESOURCES.set(resources)
    try:
        yield
    finally:
        _COMPILATION_RESOURCES.reset(token)


def host_domain():
    """Discover one allowed CPU NUMA domain without creating worker threads."""
    from .topology import CpuTopology
    from .block_resources import worker_cache_bytes
    topology = CpuTopology.host()
    node = min(cpu.node for cpu in topology.cpus)
    cpus = tuple(cpu.cpu for cpu in topology.cpus if cpu.node == node)
    from .performance_profile import host_profiles
    target = Target.host()
    return ExecutionResources(target, len(cpus), worker_cache_bytes(cpus), host_profiles(target)), cpus


@dataclass(frozen=True)
class ExecutionResources:
    """Describe one execution domain without creating threads or probing a host.

    ``cache_bytes`` is the usable private-cache capacity per worker, not a
    memory allocation or placement request. None leaves cache-based reuse
    decisions conservative. Kernel tile dimensions remain compiler decisions.
    """
    target: Target
    workers: int
    cache_bytes: int | None = None
    performance_profiles: tuple = field(default=(), compare=False, repr=False)

    def to_dict(self):
        return dict(target=self.target.to_dict(), workers=self.workers, cache_bytes=self.cache_bytes)

    def __post_init__(self):
        from .candidate_cost import TargetPerformanceProfile
        object.__setattr__(self, 'performance_profiles', tuple(self.performance_profiles))
        if any(not isinstance(p, TargetPerformanceProfile) for p in self.performance_profiles):
            raise TypeError('execution calibration requires performance profiles')
        if not isinstance(self.target, Target):
            raise TypeError('execution resources require a Target')
        if type(self.workers) is not int or not 1 <= self.workers < 2**31:
            raise ValueError('execution worker budget must be a positive INT32 integer')
        if self.cache_bytes is not None and (type(self.cache_bytes) is not int or self.cache_bytes <= 0):
            raise ValueError('private cache budget must be a positive integer or None')
