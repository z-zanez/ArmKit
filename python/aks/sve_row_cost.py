"""Compare row-cache plans by complete-scan expression work, not use counts."""
from collections import Counter

from .sve_row_schedule import row_reduction_groups
from .sve_row_cache import cached_row_nodes, preferred_cached_rows, row_cache_storage


_MATH = ('exp', 'log', 'tanh', 'sin', 'cos', 'sqrt', 'div')


def row_cache_work(lowerer, nodes):
    """Count logical full-row operations, cache reads and producer writes."""
    from .expression_work import expression_work
    shape = lowerer.kernel.outputs[0].shape
    consumers = [tuple(n.args[0] for n in group)
                 for group in row_reduction_groups(lowerer)
                 if group[0].op in {'sum', 'min', 'max'}]
    consumers.extend((node,) for node in lowerer.kernel.outputs)
    result = expression_work(consumers, nodes,
        boundaries=(n for n in lowerer.kernel.nodes if n.op in {'sum', 'min', 'max'}))
    work = Counter()
    for node, count in result.evaluations.items():
        if node.shape == shape and node.op != 'constant':
            work[node.op] += count
    work['cache_read'] = sum(result.reloads.values())
    work['cache_write'] = sum(result.stores.values())
    return work, result.reloads


def cost_selected_row_nodes(lowerer, previous):
    """Bounded swaps require less math without increasing any counted work."""
    if not previous or not preferred_cached_rows(lowerer, previous):
        return previous
    candidates = cached_row_nodes(lowerer, cache_limit=17, byte_limit=1 << 30, demand=False)
    if len(candidates) > 16 or all(node in previous for node in candidates):
        return previous
    slots = len(set(row_cache_storage(lowerer, previous, enabled=True)))
    selected = tuple(previous)
    work, _ = row_cache_work(lowerer, selected)
    # A local search keeps compile-time bounded, including peak-expanded plans.
    # Per-operation dominance avoids importing GPU latency weights onto Arm.
    for _ in range(2):
        winner, best = selected, work
        best_math = sum(best[op] for op in _MATH)
        for index in range(len(selected)):
            for node in candidates:
                if node in selected:
                    continue
                trial = (*selected[:index], node, *selected[index+1:])
                if len(set(row_cache_storage(lowerer, trial, enabled=True))) > slots:
                    continue
                trial_work, reads = row_cache_work(lowerer, trial)
                math_work = sum(trial_work[op] for op in _MATH)
                if (math_work < best_math and all(reads.values())
                        and all(count <= work[op] for op, count in trial_work.items())):
                    winner, best, best_math = trial, trial_work, math_work
        if winner == selected:
            break
        selected, work = winner, best
    return selected
