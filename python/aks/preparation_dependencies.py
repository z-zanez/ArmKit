"""Task-preserving producer/consumer DAGs for shared packing in ready programs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PreparationGroup:
    first: int
    count: int
    parents: tuple


def preparation_groups(stages):
    """Use validated lowering facts, never tensor values or buffer-name aliases.

    Producer shards stay together until the entire declared region is ready.
    Task declaration order is unchanged, preserving failure and trace indices.
    The ordinary staged launch deliberately does not use this expansion.
    """
    data = stages.plan.to_dict()
    producers, consumers = stages.producers, stages.consumers
    splits = data.get('preparation_splits', 1)
    if type(splits) is not int or splits < 1:
        raise ValueError('invalid preparation split count')
    regions = data['preparations']
    recorded = data.get('producer_tasks')
    if recorded is not None and len(recorded) != len(producers):
        raise ValueError('preparation producer count mismatch')
    required = [set() for _ in consumers]
    seen = set()
    spans, first = [], 0
    for index, group in enumerate(regions):
        source = group['producer']
        if first >= len(producers):
            raise ValueError('preparation producer count mismatch')
        count = producers[first].shards if recorded is not None else splits
        if (type(count) is not int or count < 1 or first + count > len(producers)
                or ('preparation_splits' in data and count != splits)):
            raise ValueError('invalid preparation shard count')
        for shard in range(count):
            spec = producers[first + shard]
            if (spec.role, spec.task, spec.region, spec.shard, spec.shards) != (
                    'prepare', source['task'], source['region'], shard, count):
                raise ValueError('preparation producer order mismatch')
            if recorded is not None and recorded[first + shard] != dict(
                    task=spec.task, region=spec.region, shard=shard, shards=count):
                raise ValueError('preparation producer metadata mismatch')
        spans.append(PreparationGroup(first, count, ()))
        first += count
        if not group['consumers']:
            raise ValueError('preparation has no consumer')
        for use in group['consumers']:
            task = use['task']
            key = (task, use['region'])
            if type(task) is not int or not 0 <= task < len(consumers) or key in seen:
                raise ValueError('invalid or duplicate preparation consumer')
            seen.add(key)
            required[task].add(index)
    if first != len(producers):
        raise ValueError('preparation producer count mismatch')
    for task, spec in enumerate(consumers):
        if spec.role != 'compute' or spec.task != task or spec.region is not None:
            raise ValueError('preparation consumer order mismatch')
    # No independence to expose: keep the existing two groups and scheduler cost.
    if all(len(parents) == len(regions) for parents in required):
        return (PreparationGroup(0, len(producers), ()),
                PreparationGroup(len(producers), len(consumers), (0,)))
    groups = spans
    for task, parents in enumerate(required):
        parents = tuple(sorted(parents))
        first = len(producers) + task
        if task and groups[-1].parents == parents:
            previous = groups[-1]
            groups[-1] = PreparationGroup(previous.first, previous.count + 1, parents)
        else:
            groups.append(PreparationGroup(first, 1, parents))
    return tuple(groups)


def _boundaries(branch):
    used = {p for group in branch for p in group.parents}
    return (tuple(i for i, group in enumerate(branch) if not group.parents),
            tuple(i for i in range(len(branch)) if i not in used))


def compact_branches(branches, edges):
    """Factor whole-call fanout/fanin only when it strictly removes edges.

    Empty boundary groups do no numerical work and keep flattened task indices.
    Source joins are chosen first; entry gates use the resulting smaller fanin.
    No cartesian product is constructed to decide whether factoring helps.
    """
    branches = tuple(tuple(branch) for branch in branches)
    edges = tuple(sorted(set(edges)))
    if not edges or all(len(branch) <= 1 for branch in branches):
        return branches
    boundary_cache, boundaries = {}, []
    for branch in branches:
        if id(branch) not in boundary_cache:
            boundary_cache[id(branch)] = _boundaries(branch)
        boundaries.append(boundary_cache[id(branch)])
    branches = list(branches)
    incoming = [[] for _ in branches]
    successor_roots = [0] * len(branches)
    for source, target in edges:
        successor_roots[source] += len(boundaries[target][0])
        incoming[target].append(source)
    for source, branch in enumerate(branches):
        roots, sinks = boundaries[source]
        count, fanout = len(sinks), successor_roots[source]
        if count * fanout > count + fanout:
            branches[source] += (PreparationGroup(sum(g.count for g in branch), 0, sinks),)
            boundaries[source] = roots, (len(branch),)
    for target, branch in enumerate(branches):
        roots, _ = boundaries[target]
        fanin = sum(len(boundaries[source][1]) for source in incoming[target])
        count = len(roots)
        if fanin * count > fanin + count:
            branches[target] = (PreparationGroup(0, 0, ()),) + tuple(
                PreparationGroup(g.first, g.count, tuple(p + 1 for p in g.parents) if g.parents else (0,))
                for g in branch)
    return tuple(branches)


def connect_branches(branches, edges):
    """Keep whole-call edges: every source sink gates every target root."""
    roots, sinks, parents = [], [], []
    for branch in branches:
        offset = len(parents)
        local_roots, local_sinks = _boundaries(branch)
        roots.append(tuple(offset + i for i in local_roots))
        sinks.append(tuple(offset + i for i in local_sinks))
        parents.extend([offset + p for p in group.parents] for group in branch)
    for source, target in edges:
        for root in roots[target]:
            parents[root].extend(sinks[source])
    return tuple(tuple(sorted(set(values))) for values in parents)


def ready_dependencies(branches, edges):
    """Choose factored or direct dispatch edges after removing implied edges.

    Task order and complete reachability stay unchanged. Compare the direct
    form only when its edge expansion is bounded; large fanouts retain the
    existing linear-size factoring without constructing the Cartesian product.
    """
    from .graph import _minimal_dependencies
    branches = tuple(tuple(branch) for branch in branches)
    edges = tuple(sorted(set(edges)))
    compact = compact_branches(branches, edges)
    parents = _minimal_dependencies(connect_branches(compact, edges))
    if compact == branches:
        return compact, parents
    boundaries = [_boundaries(branch) for branch in branches]
    direct_size = sum(len(group.parents) for branch in branches for group in branch)
    direct_size += sum(len(boundaries[source][1]) * len(boundaries[target][0]) for source, target in edges)
    if direct_size <= 65536:
        direct = _minimal_dependencies(connect_branches(branches, edges))
        if sum(map(len, direct)) <= sum(map(len, parents)):
            return branches, direct
    return compact, parents


def coalesce_ready_groups(counts, parents):
    """Join adjacent nonempty groups with identical readiness and consumers.

    Every successor already waits for all joined tasks. No new task ordering is
    introduced, and contiguous runs preserve flattened failure/trace indices.
    Empty forwarding groups retain their existing boundaries.
    """
    if len(counts) != len(parents):
        raise ValueError('dispatch group counts and dependencies differ')
    successors = [[] for _ in parents]
    for node, values in enumerate(parents):
        for parent in values:
            successors[parent].append(node)
    runs, mapping = [], []
    for node, count in enumerate(counts):
        first = runs[-1][0] if runs else None
        if (count and first is not None and counts[first]
                and parents[node] == parents[first] and successors[node] == successors[first]):
            runs[-1].append(node)
        else:
            runs.append([node])
        mapping.append(len(runs)-1)
    dependencies = tuple(tuple(sorted({mapping[p] for p in parents[run[0]]})) for run in runs)
    return tuple(tuple(run) for run in runs), dependencies
