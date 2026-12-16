"""Bounded joint schedule discovery for heterogeneous prepared graphs."""

from collections.abc import Mapping
from dataclasses import dataclass
import json

from .auto_schedule import plan_schedules
from .group import GroupCompilationEstimate, KernelGroup
from .runtime import CompilationEstimate, workspace_layout
from .schedule import Schedule
from .target import Target
from .tuning import _json


_POLICIES = ('auto', 'static', 'dynamic', 'caller', 'ready')
_MEMBER_OPTIONS = frozenset(('bf16_mode', 'output_layout', 'task_waves', 'search_space',
                             'preparation_splits', 'za_export_rows', 'selection_blocks'))


@dataclass(frozen=True)
class GroupScheduleConfig:
    """Member schedules plus a whole-graph policy, not independent winners."""

    schedules: tuple
    backend: str = 'llvm'
    policy: str = 'ready'

    def __post_init__(self):
        object.__setattr__(self, 'schedules', tuple(self.schedules))
        if any(not isinstance(s, Schedule) for s in self.schedules):
            raise TypeError('group configurations require Schedule members')
        if self.backend not in ('llvm', 'c'): raise ValueError('backend must be llvm or c')
        if self.policy not in _POLICIES: raise ValueError('invalid group graph policy')
        if len({s.threads for s in self.schedules if s.threads > 1}) > 1:
            raise ValueError('group members must share one worker budget')

    def to_dict(self):
        return dict(schedules=[s.to_dict() for s in self.schedules],
                    backend=self.backend, policy=self.policy)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) != {'schedules', 'backend', 'policy'}:
            raise ValueError('invalid group tuning configuration record')
        return cls(tuple(Schedule(**s) for s in data['schedules']), data['backend'], data['policy'])


class GroupSchedulePlan:
    """Immutable discovery evidence; configuration order is not a speed ranking."""

    def __init__(self, report):
        self._text = _json(report)

    @property
    def report(self): return json.loads(self._text)

    @property
    def configurations(self):
        return tuple(GroupScheduleConfig(tuple(Schedule(**s) for s in row['configuration']['schedules']),
                                         row['configuration']['backend'], row['configuration']['policy'])
                     for row in self.report['candidates'] if row['status'] == 'eligible')


def _execution_key(config):
    data = config.to_dict()
    if config.policy in ('static', 'dynamic', 'ready'):
        # These graph policies replace every branch's internal task policy.
        # Auto/caller may preserve singleton/ordered branch policies instead.
        for schedule in data['schedules']: schedule.pop('task_policy', None)
    return _json(data)


def _options(value, count):
    if value is None: return ({},) * count
    if isinstance(value, Mapping):
        if set(value) - _MEMBER_OPTIONS:
            raise ValueError('member_options cannot override the shared backend, workers or workspace budget')
        value = (value,) * count
    else: value = tuple(value)
    if len(value) != count or any(not isinstance(v, Mapping) for v in value):
        raise ValueError('member_options requires one mapping per group member')
    if any(set(v) - _MEMBER_OPTIONS for v in value):
        raise ValueError('member_options cannot override the shared backend, workers or workspace budget')
    return tuple(dict(v) for v in value)


def _joint_indices(choices, workers):
    """Cover coarse, tiled and mixed graphs without a Cartesian expansion."""
    def pick(key):
        return tuple(min(range(len(rows)), key=lambda i: (*key(rows[i]), i)) for rows in choices)

    compact = pick(lambda r: (r['estimate']['workspace_bytes'], r['estimate']['task_count']))
    serial = pick(lambda r: (r['configuration']['schedule']['threads'] != 1,))
    share = max(1, (workers + len(choices) - 1) // max(1, len(choices)))
    balanced = pick(lambda r: (abs(r['estimate']['task_count'] - share),
                               r['estimate']['workspace_bytes']))
    tiled = pick(lambda r: (r['configuration']['schedule']['threads'] == 1,
                            abs(r['estimate']['task_count'] - workers),
                            r['estimate']['workspace_bytes']))
    for name, indices in (('minimum-workspace', compact), ('coarse-members', serial),
                          ('shared-task-budget', balanced), ('tiled-members', tiled)):
        yield name, indices
    # Synchronized sweeps exercise interactions; round-robin coordinate changes
    # retain mixed serial/parallel choices even when member spaces differ in size.
    sweeps = []
    for rows in choices:
        serial = [i for i, r in enumerate(rows) if r['configuration']['schedule']['threads'] == 1]
        parallel = [i for i, r in enumerate(rows) if r['configuration']['schedule']['threads'] > 1]
        sweeps.append(tuple(bucket[j] for j in range(max(len(serial), len(parallel)))
                            for bucket in (serial, parallel) if j < len(bucket)))
    for depth in range(max((len(order) for order in sweeps), default=0)):
        yield 'joint-sweep', tuple(order[depth % len(order)] for order in sweeps)
        for member, order in enumerate(sweeps):
            if depth >= len(order): continue
            indices = list(balanced)
            indices[member] = order[depth]
            yield 'member-variation', tuple(indices)


def plan_group_schedules(group, *, compiler, target, backend='llvm', workers=1,
                         workspace_limit=1 << 30, max_candidates=32,
                         policies=('static', 'ready'), member_options=None):
    """Inspect bounded joint configurations, without building or timing them.

    Ordinary discovery supplies each member's legal schedules. Whole-group
    proposals cover coarse kernels, per-pool task budgets, tiled kernels and
    mixed configurations. Workspace is summed with the runtime's alignment,
    never treated as an independent allowance per member. The bound counts
    rejected proposals too. Member discovery itself retains its existing space.

    Task counts only diversify proposals: unequal workloads, dependencies and
    packing make them unsuitable as a runtime or occupancy prediction. Bindings
    and graph dependencies are checked by GroupedExecutable.prepare, not here.
    No independent member measurement is used to choose a group configuration.
    """
    if not isinstance(group, KernelGroup) or not group.is_concrete:
        raise ValueError('group discovery requires a concrete KernelGroup; bind inputs first')
    if not isinstance(target, Target): raise TypeError('expected Target')
    if backend not in ('llvm', 'c'): raise ValueError('backend must be llvm or c')
    if type(workers) is not int or workers < 1: raise ValueError('workers must be positive')
    if type(workspace_limit) is not int or workspace_limit < 0:
        raise ValueError('workspace_limit must be nonnegative')
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError('max_candidates must be positive')
    if (not isinstance(policies, (tuple, list)) or not policies
            or any(not isinstance(p, str) or p not in _POLICIES for p in policies)
            or len(set(policies)) != len(policies)):
        raise ValueError('policies must be unique graph policies in a nonempty ordered sequence')
    options = _options(member_options, len(group.kernels))
    plans, cache = [], {}
    for kernel, opts in zip(group.kernels, options):
        key = kernel.digest, _json(opts)
        if key not in cache:
            cache[key] = plan_schedules(kernel, compiler=compiler, target=target, backend=backend,
                threads=workers, workspace_limit=workspace_limit, **opts).report
        plans.append(cache[key])
    choices = [tuple(dict(row, member_row=i) for i, row in enumerate(plan['candidates'])
                     if row['status'] == 'eligible') for plan in plans]
    missing = [i for i, rows in enumerate(choices) if not rows]
    rows, seen, exact, truncated = [], set(), set(), False
    equivalent = 0
    if not missing:
        for origin, indices in _joint_indices(choices, workers):
            selected = [choices[i][j] for i, j in enumerate(indices)]
            schedules = tuple(Schedule(**row['configuration']['schedule']) for row in selected)
            for policy in policies:
                config = GroupScheduleConfig(schedules, backend, policy)
                if config in exact: continue
                exact.add(config)
                key = _execution_key(config)
                if key in seen:
                    equivalent += 1
                    continue
                if len(rows) == max_candidates:
                    truncated = True
                    break
                seen.add(key)
                members = tuple(CompilationEstimate(**row['estimate']) for row in selected)
                offsets, size = workspace_layout(m.workspace_bytes for m in members)
                estimate = GroupCompilationEstimate(members, offsets, size, workers)
                rows.append(dict(configuration=config.to_dict(), origin=origin,
                    member_rows=[row['member_row'] for row in selected], estimate=estimate.to_dict(),
                    status='eligible' if size <= workspace_limit else 'workspace-skipped'))
            if truncated: break
    return GroupSchedulePlan(dict(format='aks-group-schedule-discovery', version=1,
        group=group.to_dict(include_sources=False), target=target.to_dict(), toolchain=compiler.identity,
        backend=backend, workers=workers, workspace_limit=workspace_limit, max_candidates=max_candidates,
        policies=list(policies), member_options=options, member_plans=plans, candidates=rows,
        members_without_candidates=missing, truncated=truncated, policy_equivalent_proposals=equivalent,
        enumeration='anchors-joint-sweeps-round-robin-member-variations-v1',
        binding_dependencies_checked=False, compilation_performed=False, execution_performed=False,
        performance_predicted=False))
