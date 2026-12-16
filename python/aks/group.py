"""Heterogeneous kernel groups on the existing prepared native graph runtime."""

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json

import numpy as np

from .ir import Kernel
from .schedule import Schedule
from .types import valid_name


def _bindings(inputs, count):
    if isinstance(inputs, Mapping):
        raise TypeError('group inputs require one mapping per member')
    inputs = tuple(inputs)
    if len(inputs) != count or any(not isinstance(item, Mapping) for item in inputs):
        raise ValueError('group inputs require one mapping per member')
    return tuple(dict(item) for item in inputs)


@dataclass(frozen=True)
class KernelGroup:
    """Ordered independent expressions; symbolic dimensions are member-local.

    Bound output/input aliases may introduce dependencies at preparation time.
    The resulting graph preserves that memory order, not assumed independence.
    """

    name: str
    kernels: tuple

    def __post_init__(self):
        if not valid_name(self.name): raise ValueError('group name must be an identifier')
        object.__setattr__(self, 'kernels', tuple(self.kernels))
        if any(not isinstance(kernel, Kernel) for kernel in self.kernels):
            raise TypeError('group members must be Kernel expressions')

    @property
    def is_concrete(self): return all(kernel.is_concrete for kernel in self.kernels)

    def bind(self, inputs):
        arrays = _bindings(inputs, len(self.kernels))
        return KernelGroup(self.name, tuple(kernel.bind(values) for kernel, values in zip(self.kernels, arrays)))

    def interpret(self, inputs):
        arrays = _bindings(inputs, len(self.kernels))
        return tuple(kernel.interpret(**values) for kernel, values in zip(self.kernels, arrays))

    def to_dict(self, *, include_sources=True):
        return dict(format='aks-kernel-group', version=1, name=self.name,
                    kernels=[kernel.to_dict(include_sources=include_sources) for kernel in self.kernels])

    def to_json(self, *, include_sources=True):
        return json.dumps(self.to_dict(include_sources=include_sources), sort_keys=True)

    @classmethod
    def from_json(cls, text):
        data = json.loads(text)
        if (type(data) is not dict or data.get('format') != 'aks-kernel-group'
                or type(data.get('version')) is not int or data['version'] != 1
                or not isinstance(data.get('kernels'), list) or not valid_name(data.get('name'))):
            raise ValueError('invalid kernel group format')
        try:
            return cls(data['name'], tuple(Kernel.from_json(json.dumps(k)) for k in data['kernels']))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('invalid kernel group member') from exc

    @property
    def digest(self):
        return hashlib.sha256(self.to_json(include_sources=False).encode()).hexdigest()


def _schedules(group, schedules, workers):
    if not isinstance(group, KernelGroup): raise TypeError('expected KernelGroup')
    if not group.is_concrete: raise ValueError('bind symbolic group members before compilation')
    if schedules is None or isinstance(schedules, Schedule):
        schedules = (schedules or Schedule(),) * len(group.kernels)
    else:
        schedules = tuple(schedules)
    if len(schedules) != len(group.kernels) or any(not isinstance(s, Schedule) for s in schedules):
        raise ValueError('one Schedule is required per group member')
    if workers is None: workers = max((s.threads for s in schedules), default=1)
    if type(workers) is not int or workers < 1: raise ValueError('group worker budget must be positive')
    if any(s.threads not in (1, workers) for s in schedules):
        raise ValueError('member threads must be one or match the shared pool worker budget')
    return schedules, workers


@dataclass(frozen=True)
class GroupCompilationEstimate:
    members: tuple
    workspace_offsets: tuple
    workspace_bytes: int
    workers: int

    def __post_init__(self):
        from .runtime import CompilationEstimate, workspace_layout
        object.__setattr__(self, 'members', tuple(self.members))
        object.__setattr__(self, 'workspace_offsets', tuple(self.workspace_offsets))
        if any(not isinstance(m, CompilationEstimate) for m in self.members):
            raise TypeError('group estimates require member CompilationEstimate records')
        if type(self.workers) is not int or self.workers < 1:
            raise ValueError('group worker budget must be positive')
        offsets, size = workspace_layout(m.workspace_bytes for m in self.members)
        if self.workspace_offsets != offsets or type(self.workspace_bytes) is not int or self.workspace_bytes != size:
            raise ValueError('group workspace layout differs from member estimates')

    @property
    def task_count(self): return sum(member.task_count for member in self.members)

    def to_dict(self):
        return dict(version=1, members=[member.to_dict() for member in self.members],
                    workspace_offsets=list(self.workspace_offsets), workspace_bytes=self.workspace_bytes,
                    workers=self.workers, task_count=self.task_count,
                    unique_source_hashes=sorted({h for m in self.members for h in m.source_hashes}),
                    source_bytes_upper_bound=sum(m.source_bytes for m in self.members),
                    measured=False, cross_member_packing_reuse=False)


def inspect_group(compiler, group, *, schedules=None, backend='llvm', target=None, workers=None):
    from .runtime import workspace_layout
    schedules, workers = _schedules(group, schedules, workers)
    if backend not in ('llvm', 'c'): raise ValueError('backend must be llvm or c')
    estimates = tuple(compiler.inspect(k, schedule=s, backend=backend, target=target)
                      for k, s in zip(group.kernels, schedules))
    offsets, size = workspace_layout(e.workspace_bytes for e in estimates)
    return GroupCompilationEstimate(estimates, offsets, size, workers)


@dataclass(frozen=True)
class GroupedExecutable:
    group: KernelGroup
    children: tuple
    schedules: tuple
    pool: object
    estimate: GroupCompilationEstimate

    def __post_init__(self):
        object.__setattr__(self, 'children', tuple(self.children))
        schedules, _ = _schedules(self.group, self.schedules, len(self.pool.cpus))
        object.__setattr__(self, 'schedules', schedules)
        if (len(self.children) != len(self.group.kernels) or len(self.estimate.members) != len(self.children)
                or self.estimate.workers != len(self.pool.cpus)
                or any(c.kernel.digest != k.digest or c.workspace_bytes != e.workspace_bytes
                       for c, k, e in zip(self.children, self.group.kernels, self.estimate.members))):
            raise ValueError('group executable members differ from compilation contract')

    @property
    def workspace_bytes(self): return self.estimate.workspace_bytes

    def prepare(self, inputs, *, outputs=None, workspace=None, dependencies=(), policy='auto',
                buffer_checks='python', dispatch='ctypes'):
        """Return the existing PreparedGraph; no per-member Python launch on replay."""
        return self._prepare_with_layout(inputs, (self.estimate.workspace_offsets, self.workspace_bytes),
            outputs=outputs, workspace=workspace, dependencies=dependencies, policy=policy,
            buffer_checks=buffer_checks, dispatch=dispatch)

    def _prepare_with_layout(self, inputs, layout, *, outputs=None, workspace=None, dependencies=(),
                             policy='auto', buffer_checks='python', dispatch='ctypes'):
        """Composition-owned offsets still undergo ordinary bound hazard checks."""
        from .parallel import ParallelExecutable
        from .graph import _overlap
        offsets, required_bytes = layout
        if (type(required_bytes) is not int or required_bytes < 0 or len(offsets) != len(self.children)
                or any(type(offset) is not int or offset < 0 or offset % 64
                       or offset+child.workspace_bytes > required_bytes
                       for child, offset in zip(self.children, offsets))):
            raise ValueError('invalid group workspace placement')
        arrays = _bindings(inputs, len(self.children))
        self.group.bind(arrays)
        outputs = (None,) * len(self.children) if outputs is None else tuple(outputs)
        if len(outputs) != len(self.children): raise ValueError('one output tuple is required per group member')
        if workspace is None: workspace = np.empty(required_bytes, dtype=np.uint8)
        if (type(workspace) is not np.ndarray or workspace.dtype.hasobject
                or not workspace.flags.c_contiguous or not workspace.flags.writeable
                or not workspace.flags.aligned or workspace.ctypes.data % 4
                or workspace.nbytes < required_bytes):
            raise ValueError('group workspace must be writable, contiguous, float-aligned and large enough')
        storage = workspace.reshape(-1).view(np.uint8)
        calls = []
        with self.pool._borrow():
            for child, values, out, offset in zip(self.children, arrays, outputs, offsets):
                region = storage[offset:offset+child.workspace_bytes]
                prepare = child.prepare_launch if type(child) is ParallelExecutable else child.prepare
                calls.append(prepare(**values, outputs=out, workspace=region))
            if any(_overlap(workspace, a) for call in calls for a in (*call.inputs, *call.outputs)):
                raise ValueError('group workspace must not overlap any tensor')
            graph = self.pool.prepare_graph(calls, dependencies=dependencies, policy=policy,
                                            buffer_checks=buffer_checks, dispatch=dispatch)
            graph._retain_buffer_metadata((workspace,))
            return graph


def build_group(compiler, group, *, schedules=None, backend='llvm', target=None, pool,
                workspace_limit=None):
    from .pool import NativePool
    if not isinstance(pool, NativePool): raise TypeError('group compilation requires an explicit NativePool')
    schedules, workers = _schedules(group, schedules, len(pool.cpus))
    if workspace_limit is not None and (type(workspace_limit) is not int or workspace_limit < 0):
        raise ValueError('group workspace_limit must be nonnegative')
    target = target or pool.target
    with pool._borrow():
        estimate = inspect_group(compiler, group, schedules=schedules, backend=backend, target=target, workers=workers)
        if workspace_limit is not None and estimate.workspace_bytes > workspace_limit:
            raise ValueError('group workspace exceeds workspace_limit')
        compiled, children = {}, []
        for kernel, schedule in zip(group.kernels, schedules):
            key = kernel.digest, schedule
            if key not in compiled:
                child = compiler.build(kernel, schedule=schedule, backend=backend, target=target,
                                       **({'pool': pool} if schedule.threads > 1 else {}))
                child._check_target(pool.target)
                compiled[key] = child
            children.append(compiled[key])
        if any(child.workspace_bytes != member.workspace_bytes for child, member in zip(children, estimate.members)):
            raise ValueError('group compilation workspace differs from inspection')
    return GroupedExecutable(group, tuple(children), schedules, pool, estimate)
