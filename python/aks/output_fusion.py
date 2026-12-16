"""Bounded horizontal fusion of coordinate-compatible pure outputs."""

import math

from .integer import INTEGER_OPS


_POINTWISE = frozenset({
    'input', 'constant', 'constant_table', 'arange', 'add', 'sub', 'mul', 'div', 'sqrt', 'abs',
    'exp', 'log', 'tanh', 'sin', 'cos', 'cast', 'bitcast', 'minimum', 'maximum', 'lt', 'gt', 'le', 'ge',
    'eq', 'ne', 'select', 'logical_and', 'logical_or', 'logical_xor',
    'floor', 'ceil', 'trunc', 'round_even', 'logical_not', 'broadcast_to', 'index', 'gather', 'take', 'pow', 'reshape',
}) | INTEGER_OPS
_COSTLY = frozenset({'exp', 'log', 'tanh', 'sin', 'cos', 'pow'})


def root_output_groups(outputs, materialized, strategies=None):
    """Coalesce independent public outputs without changing their ABI positions.

    Only total pointwise runs can be reordered. Indexed reads, checks, reference
    effects and unsupported operations remain barriers. Internal state updates
    continue to use the order-preserving planner directly.
    """
    groups = output_groups(outputs, materialized, strategies)
    if not 2 <= len(groups) <= 32:
        return groups
    strategies = (None,) * len(outputs) if strategies is None else strategies
    allowed = _POINTWISE - INTEGER_OPS - {'index', 'gather', 'take'}
    examined = 0

    def independent(group):
        nonlocal examined
        pending = [output for _, output in group]
        seen = set()
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            examined += 1
            if examined > 4096:
                return False
            if node in materialized:
                continue
            if node.op not in allowed:
                return False
            pending.extend(node.args)
        return True

    safe = [independent(group) for group in groups]
    if examined > 4096:
        return groups
    result, pending = [], list(zip(groups, safe))
    while pending:
        group, movable = pending.pop(0)
        if movable and len(group) < 8:
            run = [group]
            index = 0
            while index < len(pending) and len(run) + len(pending[index][0]) <= 8:
                other, other_movable = pending[index]
                if (not other_movable or group[0][1].shape != other[0][1].shape
                        or strategies[group[0][0]] != strategies[other[0][0]]):
                    break
                run.append(other)
                index += 1
            if len(run) > 1:
                joined = tuple(item for part in run for item in part)
                try:
                    proposed = output_groups(
                        tuple(node for _, node in joined), materialized,
                        tuple(strategies[position] for position, _ in joined),
                        allow_intervening=True)
                except TypeError as error:
                    # Tests and downstream analysis may replace the legacy
                    # helper with a three-argument baseline splitter.
                    if 'allow_intervening' not in str(error):
                        raise
                    proposed = output_groups(
                        tuple(node for _, node in joined), materialized,
                        tuple(strategies[position] for position, _ in joined))
                if len(proposed) == 1:
                    group = joined
                    del pending[:index]
        result.append(group)
    return tuple(result)


def output_cache_nodes(group, materialized):
    """Select a small frontier of shared costly, full-shaped pure expressions."""
    counts = {}
    for _, output in group:
        seen = set()
        def count(node):
            if node in seen:
                return
            seen.add(node)
            counts[node] = counts.get(node, 0) + 1
            if node not in materialized:
                for arg in node.args:
                    count(arg)
        count(output)
    shape = group[0][1].shape
    candidates = {node for node, count in counts.items() if count > 1
                  and node.op in _COSTLY and node.shape == shape
                  and node not in materialized}
    selected = []
    seen = set()
    def visit(node):
        if node in seen:
            return
        seen.add(node)
        if node in candidates:
            selected.append(node)
        elif node not in materialized:
            for arg in node.args:
                visit(arg)
    for _, output in group:
        visit(output)
    return tuple(selected) if len(selected) <= 4 else ()


def output_groups(outputs, materialized, strategies=None, *, allow_intervening=False):
    """Keep effects/layout changes separate and bound cross-output live values.

    Output bindings already prohibit input/output and output/output overlap for
    multiple outputs. Materialized results are stable leaves at this boundary;
    checks and reference reads that would run during output evaluation are not.
    """
    if len(outputs) < 2:
        return tuple(((index, output),) for index, output in enumerate(outputs))
    strategies = (None,) * len(outputs) if strategies is None else strategies
    dependencies = {}
    read_frontiers = {}

    def reads(node):
        if node not in read_frontiers:
            if node in materialized:
                result = frozenset((node,))
            elif node.op == 'constant_table':
                result = frozenset((node,)) if math.prod(node.shape) > 1 else frozenset()
            elif node.op == 'input' or (node.op == 'index' and node.args[0].op == 'input'):
                result = frozenset((node,))
            elif node.op == 'take':
                result = frozenset((node,)).union(*(reads(arg) for arg in node.args[1:]))
            elif node.op == 'gather':
                result = frozenset().union(*(reads(arg) for arg in node.args[1:]))
            else:
                result = frozenset().union(*(reads(arg) for arg in node.args))
            read_frontiers[node] = result
        return read_frontiers[node]

    def collect(node):
        if node in dependencies:
            return dependencies[node]
        if node in materialized:
            result = frozenset((node,))
        elif node.op == 'index' and node.args[0].op != 'input':
            result = None
        elif node.op == 'gather' and node.args[0].op not in {'input','constant_table'} and node.args[0] not in materialized:
            result = None
        elif node.op == 'take' and node.args[0] not in materialized:
            result = None
        elif node.op == 'reshape' and (tuple(d for d in node.shape if d != 1) !=
                                      tuple(d for d in node.args[0].shape if d != 1)):
            result = None
        elif node.op not in _POINTWISE:
            result = None
        else:
            children = [collect(arg) for arg in node.args]
            result = None if any(child is None for child in children) else frozenset((node,)).union(*children)
        dependencies[node] = result
        return result

    def within_budget(group):
        # Bound cross-output retention per coordinate as well as code expansion.
        # The backend still allocates the tile's values and math temporaries.
        if len(group) > 8:
            return False
        table_frontier = sum(
            node.op == 'constant_table'
            for _, output in group
            for node in (dependencies[output] or ())
        )
        if table_frontier > 2 and len(group) > 2:
            return False
        computed = set()
        computed_reads = set()
        for position, (_, output) in enumerate(group[:-1], 1):
            computed.update(dependencies[output])
            computed_reads.update(reads(output))
            frontier, seen = set(), set()
            def visit(node):
                if node in seen:
                    return
                seen.add(node)
                if node in computed:
                    if node.op != 'constant':
                        frontier.add(node)
                elif node not in materialized:
                    for arg in node.args:
                        visit(arg)
            for _, later in group[position:]:
                visit(later)
            predicates = sum(n.dtype.value == 'bool' for n in frontier)
            registers = sum(2 if n.dtype.value == 'f64' else 1 for n in frontier
                            if n.dtype.value != 'bool')
            if predicates > 8:
                return False
            if registers > 8:
                # Keep at most half the architectural vector register file live.
                # Expensive common expressions can justify this larger frontier.
                later_nodes = frozenset().union(*(dependencies[o] for _, o in group[position:]))
                shared_cost = sum(16 if n.op in _COSTLY else 4 if n.op in {'sqrt', 'div'} else 1
                                  for n in computed & later_nodes
                                  if n.op not in {'input', 'constant', 'index'})
                # Shared arithmetic can also avoid whole input traversals.
                # Count actual read views once, including broadcast operands.
                later_reads = frozenset().union(*(reads(o) for _, o in group[position:]))
                shared_cost += 4 * len(computed_reads & later_reads)
                if registers > 16 or shared_cost < 4 * registers:
                    return False
        return True

    def saved_work(nodes):
        return sum(16 if n.op in _COSTLY else 4 if n.op in {'sqrt', 'div'} else 1
                   for n in nodes if n.op not in {'input', 'constant', 'index', 'reshape', 'broadcast_to'})

    if allow_intervening and len(outputs) <= 8 and len({output.shape for output in outputs}) == 1:
        occurrence = {}
        for output in outputs:
            nodes = collect(output)
            if nodes is None:
                break
            for node in nodes:
                occurrence[node] = occurrence.get(node, 0) + 1
        else:
            shared = {node for node, count in occurrence.items() if count > 1
                      and node.op not in {'input', 'constant', 'index', 'reshape', 'broadcast_to'}}
            if shared and saved_work(shared) >= 16 and within_budget(tuple(enumerate(outputs))):
                return (tuple(enumerate(outputs)),)

    groups, group, shared, shared_reads, signature = [], [], set(), set(), None
    for index, output in enumerate(outputs):
        nodes = collect(output) if math.prod(output.shape) else None
        useful = ({node for node in nodes if node not in materialized}
                  if nodes is not None else set())
        key = output.shape, strategies[index]
        overlap = useful & shared
        current_reads = ({node for node in reads(output) if node.shape == output.shape or
                          (node.op == 'constant_table' and node.shape == output.shape[-1:]
                           and node.shape[0] > 1)}
                         if nodes is not None and output.shape else set())
        # Four shared loads can justify fusion within the existing live-value cap.
        saved_loads = 4 * len(current_reads & shared_reads)
        profitable = any(n.op in _COSTLY for n in overlap) or saved_work(overlap) + saved_loads >= 16
        # A scalar broadcast store may sit between two consumers of expensive
        # shared work. Include it only when the following consumer repays fusion.
        bridge = (nodes is not None and all(n.op in {'input', 'constant', 'broadcast_to'} for n in nodes)
                  and all(not n.shape for n in nodes if n.op == 'input'))
        if bridge and index+1 < len(outputs) and outputs[index+1].shape == output.shape:
            following = collect(outputs[index+1])
            profitable |= following is not None and saved_work(shared & following) >= 16
        if (group and profitable and key == signature
                and within_budget([*group, (index, output)])):
            group.append((index, output))
            shared.update(useful)
            shared_reads.update(current_reads)
        else:
            if group:
                groups.append(tuple(group))
            group, shared, signature = [(index, output)], useful, key
            shared_reads = current_reads
    if group:
        groups.append(tuple(group))
    return tuple(groups)
