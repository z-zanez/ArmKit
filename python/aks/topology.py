"""Explicit Linux CPU selection within a caller's existing affinity budget."""

from dataclasses import dataclass
import os
from pathlib import Path
import re


def parse_cpu_list(value):
    """Decode Linux cpulist syntax, including an empty memory-only node."""
    cpus = set()
    if not value.strip(): return ()
    for part in value.strip().split(','):
        if not re.fullmatch(r'[0-9]+(?:-[0-9]+)?', part):
            raise ValueError(f'invalid Linux CPU list: {value!r}')
        bounds = tuple(map(int, part.split('-')))
        first, last = bounds[0], bounds[-1]
        if first > last: raise ValueError(f'reversed CPU range: {part}')
        cpus.update(range(first, last + 1))
    return tuple(sorted(cpus))


@dataclass(frozen=True)
class Cpu:
    cpu: int
    node: int
    socket: int
    core: int

    def __post_init__(self):
        if any(type(value) is not int or value < 0 for value in
               (self.cpu, self.node, self.socket, self.core)):
            raise ValueError('CPU, NUMA, socket and core IDs must be nonnegative integers')


@dataclass(frozen=True)
class CpuCache:
    """Reported cache geometry, not a guarantee about physical address indexing."""

    level: int
    kind: str
    shared_cpus: tuple
    size_bytes: int | None
    line_bytes: int | None
    sets: int | None
    ways: int | None
    partitions: int | None

    def __post_init__(self):
        if type(self.level) is not int or self.level < 1 or self.kind not in ('Data', 'Instruction', 'Unified'):
            raise ValueError('invalid cache level or type')
        cpus = tuple(self.shared_cpus)
        if not cpus or any(type(c) is not int or c < 0 for c in cpus) or len(set(cpus)) != len(cpus):
            raise ValueError('cache sharing requires distinct CPU IDs')
        object.__setattr__(self, 'shared_cpus', tuple(sorted(cpus)))
        for key in ('size_bytes', 'line_bytes', 'sets', 'ways', 'partitions'):
            value = getattr(self, key)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError('cache geometry must be positive or unknown')

    def to_dict(self):
        result = {key: getattr(self, key) for key in
                  ('level', 'kind', 'size_bytes', 'line_bytes', 'sets', 'ways', 'partitions')}
        result['shared_cpus'] = list(self.shared_cpus)
        fields = (self.size_bytes, self.line_bytes, self.sets, self.ways, self.partitions)
        result['geometry_consistent'] = (self.size_bytes == self.line_bytes * self.sets * self.ways * self.partitions
                                         if all(v is not None for v in fields) else None)
        return result


def _cache_size(value):
    match = re.fullmatch(r'([0-9]+)([KMG]?)', value.strip())
    if match is None: raise ValueError('invalid sysfs cache size')
    size = int(match[1]) * (1024 ** ('', 'K', 'M', 'G').index(match[2]))
    return size or None


@dataclass(frozen=True)
class CpuTopology:
    """Allowed online CPUs; this snapshot never grants access to additional CPUs.

    NUMA node IDs describe CPU locality, not HBM/DDR type. Selecting CPUs does
    not place buffers, widen process affinity, or reserve cores from other pools.
    """

    cpus: tuple

    def __post_init__(self):
        records = tuple(self.cpus)
        if not records or any(not isinstance(cpu, Cpu) for cpu in records):
            raise ValueError('topology requires nonempty Cpu records')
        if len({cpu.cpu for cpu in records}) != len(records):
            raise ValueError('duplicate CPU IDs in topology')
        cores = {}
        for cpu in records:
            if cores.setdefault((cpu.socket, cpu.core), cpu.node) != cpu.node:
                raise ValueError('one physical core cannot span NUMA nodes')
        object.__setattr__(self, 'cpus', tuple(sorted(records, key=lambda cpu: cpu.cpu)))

    @classmethod
    def discover(cls, allowed, *, sysfs='/sys/devices/system/cpu'):
        allowed = tuple(allowed)
        if (not allowed or any(type(cpu) is not int or cpu < 0 for cpu in allowed)
                or len(set(allowed)) != len(allowed)):
            raise ValueError('allowed CPUs must be distinct nonnegative integers')
        root = Path(sysfs)
        try:
            online = set(parse_cpu_list((root / 'online').read_text()))
            if not set(allowed) <= online:
                raise ValueError('allowed CPU went offline; refresh affinity and topology')
            records = []
            for cpu in sorted(allowed):
                base = root / f'cpu{cpu}'
                nodes = [int(path.name[4:]) for path in base.glob('node*')
                         if re.fullmatch(r'node[0-9]+', path.name)]
                if len(nodes) != 1:
                    raise ValueError(f'CPU {cpu} requires one known NUMA node, found {nodes}')
                package = int((base / 'topology/physical_package_id').read_text())
                core = int((base / 'topology/core_id').read_text())
                records.append(Cpu(cpu, nodes[0], package, core))
            return cls(tuple(records))
        except OSError as error:
            raise RuntimeError(f'cannot discover CPU topology from {root}: {error}') from error

    @classmethod
    def host(cls):
        if not hasattr(os, 'sched_getaffinity'):
            raise NotImplementedError('CPU topology discovery currently requires Linux affinity/sysfs')
        return cls.discover(os.sched_getaffinity(0))

    def select(self, workers, *, policy='compact', numa_nodes=None, allow_smt=False):
        if type(workers) is not int or workers < 1:
            raise ValueError('workers must be a positive integer')
        if policy not in ('compact', 'spread', 'single-numa'):
            raise ValueError('CPU policy must be compact, spread or single-numa')
        if type(allow_smt) is not bool: raise ValueError('allow_smt must be bool')
        nodes = tuple(sorted({cpu.node for cpu in self.cpus}))
        if numa_nodes is not None:
            chosen = tuple(numa_nodes)
            if (not chosen or any(type(node) is not int for node in chosen)
                    or len(set(chosen)) != len(chosen) or not set(chosen) <= set(nodes)):
                raise ValueError('NUMA selection must contain distinct nodes with allowed CPUs')
            nodes = tuple(sorted(chosen))
        primary, siblings, seen = {node: [] for node in nodes}, {node: [] for node in nodes}, set()
        for cpu in self.cpus:
            if cpu.node not in primary: continue
            key = (cpu.socket, cpu.core)
            (siblings if key in seen else primary)[cpu.node].append(cpu.cpu)
            seen.add(key)
        if policy == 'single-numa':
            for node in nodes:
                candidates = primary[node] + (siblings[node] if allow_smt else [])
                if len(candidates) >= workers: return tuple(candidates[:workers])
            raise ValueError('no selected NUMA node has enough allowed physical cores/threads')

        def ordered(groups):
            if policy == 'compact': return [cpu for node in nodes for cpu in groups[node]]
            return [groups[node][i] for i in range(max(map(len, groups.values()), default=0))
                    for node in nodes if i < len(groups[node])]

        candidates = ordered(primary) + (ordered(siblings) if allow_smt else [])
        if len(candidates) < workers:
            raise ValueError('insufficient allowed physical cores/threads for CPU policy')
        return tuple(candidates[:workers])

    def to_dict(self):
        return {'scope': 'allowed-online-cpus', 'cpus': [
            {'cpu': cpu.cpu, 'node': cpu.node, 'socket': cpu.socket, 'core': cpu.core}
            for cpu in self.cpus]}

    def cache_hierarchy(self, *, sysfs='/sys/devices/system/cpu'):
        """Explicit diagnostic read; it neither expands affinity nor runs on launch.

        Shared CPU lists include siblings outside this topology's allowed set,
        but describe cache sharing only. Missing/zero geometry remains unknown.
        Missing all cache indices is an error rather than an invented layout.
        """
        records = {}
        try:
            for cpu in self.cpus:
                base = Path(sysfs) / f'cpu{cpu.cpu}' / 'cache'
                indices = sorted(p for p in base.glob('index*') if re.fullmatch(r'index[0-9]+', p.name))
                if not indices: raise RuntimeError(f'cache hierarchy unavailable for CPU {cpu.cpu}')
                for index in indices:
                    def text(name): return (index / name).read_text().strip()
                    def number(name):
                        path = index / name
                        if not path.exists(): return None
                        result = int(path.read_text())
                        if result < 0: raise ValueError('negative cache geometry')
                        return result or None
                    size = _cache_size(text('size')) if (index / 'size').exists() else None
                    record = CpuCache(int(text('level')), text('type'), parse_cpu_list(text('shared_cpu_list')),
                                      size, number('coherency_line_size'), number('number_of_sets'),
                                      number('ways_of_associativity'), number('physical_line_partition'))
                    if cpu.cpu not in record.shared_cpus: raise ValueError('CPU not included in its cache sharing set')
                    key = record.level, record.kind, record.shared_cpus
                    if key in records and records[key] != record:
                        raise ValueError('inconsistent reports for the same shared cache')
                    records[key] = record
        except OSError as error:
            raise RuntimeError(f'cannot read cache hierarchy: {error}') from error
        return tuple(records[key] for key in sorted(records))
