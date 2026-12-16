"""Compare repeated expression work after region retention and scan ordering.

Counts describe element evaluations, not cycles or machine instructions. Layout
selection requires equal intrinsic work and fewer repeated costly evaluations;
the existing cache and parallel-wave budgets still determine legal candidates.
"""
from collections import Counter
import math


def expression_cost(nodes, groups, shared, materialized, evaluated=(), retained=()):
    from .expression_work import expression_work
    from .region_reuse import _COSTLY, _FRONTIERS, _PURE, complete_group, ordered_snapshots

    costly = tuple(n for n in nodes if n.op in _COSTLY and n not in materialized)
    if not costly:
        return None
    users = {n: set() for n in nodes}
    for node in nodes:
        for argument in node.args:
            if argument in users:
                users[argument].add(node)
    stable = ordered_snapshots(nodes, materialized, evaluated, retained)
    boundaries = set(materialized) | set(retained) | {n for n in nodes if n.op in _FRONTIERS}
    regions = [tuple(a for n in group for a in n.args) for group in groups if complete_group(group, retained)]
    regions.append(tuple(n for n in nodes if not users[n]))
    edges = {n: (n.args[1],) for n in nodes if n.op == 'after' and n in stable}
    leaves = {n for n in nodes if (n.op not in _PURE and n not in edges) or n not in stable}
    work = expression_work(regions, shared, boundaries=boundaries, leaves=leaves, edges=edges)
    intrinsic, repeated = Counter(), Counter()
    for node in costly:
        size = math.prod(node.shape)
        intrinsic[node.op] += size
        repeated[node.op] += size * max(0, work.evaluations[node] - 1)
    return tuple(sorted(intrinsic.items())), tuple(sorted(repeated.items()))


def summarize(program, graph):
    intrinsic, repeated, matrices = Counter(), Counter(), Counter()
    for required, redundant in program.expression_costs:
        intrinsic.update(dict(required))
        repeated.update(dict(redundant))
    for node in graph.semantic_nodes:
        if node.op in {'matmul', 'batched_matmul'}:
            matrices[node.args[0].dtype.value] += math.prod(node.shape) * node.args[0].shape[-1]
    return dict(intrinsic=dict(intrinsic), repeated=dict(repeated), matrices=dict(matrices))


def prefer(before, after, before_grid, after_grid):
    if before is None or after is None:
        return False
    a, b = math.prod(before_grid), math.prod(after_grid)

    def totals(record, field, factor):
        return {key: value * factor for key, value in record[field].items() if value}

    if any(totals(before, field, a) != totals(after, field, b) for field in ('intrinsic', 'matrices')):
        return False
    left, right = totals(before, 'repeated', a), totals(after, 'repeated', b)
    operations = left.keys() | right.keys()
    return (any(left.get(key, 0) > right.get(key, 0) for key in operations)
            and all(left.get(key, 0) >= right.get(key, 0) for key in operations))
