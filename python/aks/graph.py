"""Dependence analysis of bound calls, preserving ordered-program memory semantics."""
from dataclasses import dataclass

import numpy as np

_TooHardError = getattr(np, 'exceptions', np).TooHardError


@dataclass(frozen=True)
class DependencyEdge:
    source: int
    target: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class DependencyPlan:
    count: int
    stages: tuple[tuple[int, ...], ...]
    edges: tuple[DependencyEdge, ...]

    def to_dict(self):
        return dict(count=self.count, stages=[list(stage) for stage in self.stages],
                    edges=[dict(source=e.source,target=e.target,reasons=list(e.reasons)) for e in self.edges])


def _overlap(left, right):
    if not left.size or not right.size:
        return False
    try:
        return bool(np.shares_memory(left, right, max_work=1024))
    except _TooHardError:
        return bool(np.may_share_memory(left, right))


def plan_dependencies(calls, *, dependencies=()):
    """Inspect current views; execution must retain and validate these metadata.

    Calls describe an ordered program. Conflicting accesses retain that order;
    explicit edges can additionally constrain independent calls. Scratch is
    private temporary state, never a tensor communication channel.
    """
    from .runtime import PreparedCall
    from .parallel import PreparedLaunch

    calls = tuple(calls)
    if any(not isinstance(call, PreparedCall) and type(call) is not PreparedLaunch for call in calls):
        raise TypeError('graph requires PreparedCall or compiler-managed PreparedLaunch')
    guards = tuple(call._guard if type(call) is PreparedLaunch else call for call in calls)
    return _plan_accesses(guards, dependencies=dependencies)


def _plan_accesses(guards, *, dependencies=(), overlap=_overlap):
    """Shared planner for real calls and metadata-only serialized layouts."""
    calls = guards
    tensors = tuple({id(a): a for call in guards for a in (*call.inputs, *call.outputs)}.values())
    scratch = tuple({id(call.workspace): call.workspace for call in guards}.values())
    accesses = tuple((getattr(call, 'reads', call.inputs), getattr(call, 'writes', call.outputs))
                     for call in guards)
    if any(overlap(workspace, array) for workspace in scratch for array in tensors):
        raise ValueError('graph workspace must not overlap any tensor input or output')
    edges = {}
    def edge(source, target, reason):
        edges.setdefault((source, target), set()).add(reason)

    for target, current in enumerate(guards):
        current_reads, current_writes = accesses[target]
        for source, previous in enumerate(guards[:target]):
            previous_reads, previous_writes = accesses[source]
            if current is previous:
                edge(source,target,'repeated-call')
            if any(overlap(a,b) for a in previous_writes for b in current_reads):
                edge(source,target,'read-after-write')
            if any(overlap(a,b) for a in previous_reads for b in current_writes):
                edge(source,target,'write-after-read')
            if any(overlap(a,b) for a in previous_writes for b in current_writes):
                edge(source,target,'write-after-write')
            if overlap(previous.workspace,current.workspace):
                edge(source,target,'workspace-reuse')
    for pair in dependencies:
        if not isinstance(pair, (tuple,list)) or len(pair)!=2:
            raise ValueError('dependency must be a pair of call indices')
        source,target = pair
        if any(type(i) is not int or not 0<=i<len(calls) for i in pair) or source==target:
            raise ValueError('dependency requires two distinct valid call indices')
        edge(source,target,'explicit')

    return _dependency_plan(len(calls), edges)


def _dependency_plan(count, edges):
    """Build a DAG from validated memory or compiler-owned transformation edges."""
    successors = [[] for _ in range(count)]
    remaining = [0]*count
    for source,target in edges:
        successors[source].append(target)
        remaining[target]+=1
    ready = tuple(i for i,count in enumerate(remaining) if count==0)
    stages=[]
    visited=0
    while ready:
        stages.append(ready)
        visited+=len(ready)
        following=[]
        for source in ready:
            for target in successors[source]:
                remaining[target]-=1
                if remaining[target]==0: following.append(target)
        ready=tuple(sorted(following))
    if visited!=count:
        raise ValueError('explicit dependencies conflict with memory order or contain a cycle')
    return DependencyPlan(count,tuple(stages),tuple(
        DependencyEdge(source,target,tuple(sorted(reasons))) for (source,target),reasons in sorted(edges.items())))


def _minimal_dependencies(parents):
    """Remove redundant edges from a validated DAG without renumbering nodes.

    This is a dispatch representation only: retain the original dependency plan
    and its reasons for diagnostics and serialization. Bound ancestry storage
    and analysis work; large graphs keep their original, already legal edges.
    """
    count = len(parents)
    if (count > 4096 or not any(len(values) > 1 for values in parents)
            or sum(map(len, parents)) * ((count + 63) // 64) > 4_000_000):
        return parents
    successors = [[] for _ in parents]
    remaining = list(map(len, parents))
    for node, values in enumerate(parents):
        for parent in values:
            successors[parent].append(node)
    order = [node for node, degree in enumerate(remaining) if not degree]
    for node in order:
        for child in successors[node]:
            remaining[child] -= 1
            if not remaining[child]:
                order.append(child)
    if len(order) != count:
        raise ValueError('dependency graph contains a cycle')
    rank = {node: index for index, node in enumerate(order)}
    ancestors, result = [0] * count, list(parents)
    for node in order:
        covered, retained = 0, set()
        # Later ancestors subsume earlier ones, irrespective of declaration order.
        for parent in sorted(parents[node], key=rank.__getitem__, reverse=True):
            if not (covered >> parent) & 1:
                retained.add(parent)
                covered |= ancestors[parent] | (1 << parent)
        ancestors[node] = covered
        if len(retained) != len(parents[node]):
            result[node] = tuple(parent for parent in parents[node] if parent in retained)
    return tuple(result)
