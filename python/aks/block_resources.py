"""Execution-domain budgets; cache capacity is never an allocation promise."""
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class CacheDomain:
    cpus: tuple
    capacity: int
    per_worker: int


def cache_domains(cpus, caches):
    """Charge all hardware sharers, including CPUs outside the launch affinity."""
    domains = {}
    for cpu in cpus:
        matches = [c for c in caches if c.level == 2 and c.kind in {'Data', 'Unified'}
                   and cpu in c.shared_cpus and c.size_bytes]
        if len(matches) != 1:
            return ()
        cache = matches[0]
        domains[cache.shared_cpus] = CacheDomain(cache.shared_cpus, cache.size_bytes,
                                               cache.size_bytes // len(cache.shared_cpus))
    return tuple(sorted(domains.values(), key=lambda d: d.cpus))


@lru_cache(maxsize=16)
def worker_cache_bytes(cpus):
    from .topology import CpuTopology
    try:
        domains = cache_domains(cpus, CpuTopology.discover(cpus).cache_hierarchy())
    except (OSError, ValueError, RuntimeError):
        return None
    return min((d.per_worker for d in domains), default=None)


def working_set_fits(scratch_bytes, source_bytes, cache_bytes):
    if cache_bytes is None or cache_bytes <= 0 or source_bytes is None:
        return False
    return scratch_bytes + source_bytes <= cache_bytes * 3 // 4
