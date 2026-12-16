"""Choose reusable expression frontiers without recognizing named kernels."""

from .partition import POINTWISE
from .sve_row_cache import expression_nodes, preferred_cached_rows, row_cache_storage
from .sve_row_cost import _MATH, row_cache_work
from .sve_row_fusion import row_fusion_shape
from .sve_row_schedule import row_reduction_groups


def reuse_row_expressions(lowerer, previous):
    """Replace caches only with less work and no additional physical storage."""
    if not previous or not preferred_cached_rows(lowerer, previous):
        return previous
    kernel = lowerer.kernel
    shape = row_fusion_shape(kernel)
    if (shape is None or len(kernel.nodes) > 256 or len(previous) > 8
            or any(n.op in {'transpose', 'reshape', 'index'} or
                   (n.op == 'sum' and dict(n.attrs).get('order') == 'reassociated')
                   for n in kernel.nodes)):
        return previous
    consumers = [expression_nodes(tuple(n.args[0] for n in group))
                 for group in row_reduction_groups(lowerer)
                 if group[0].op in {'sum', 'min', 'max'}]
    consumers.extend(expression_nodes((n,)) for n in kernel.outputs)
    candidates = tuple(n for n in reversed(kernel.nodes)
                       if n.shape == shape and n.dtype.value == 'f32'
                       and n.op in POINTWISE - {'after', 'broadcast_to'}
                       and sum(n in scan for scan in consumers) > 1)
    if len(candidates) > 64:
        return previous
    selected = tuple(previous)
    work, _ = row_cache_work(lowerer, selected)
    slots = len(set(row_cache_storage(lowerer, selected, enabled=True)))
    # A replacement can subsume other caches. Prune only never-reloaded values,
    # then re-evaluate the complete plan rather than adding local cost estimates.
    for _ in range(2):
        winner, best = selected, work
        for index in range(len(selected)):
            for node in candidates:
                if node in selected:
                    continue
                trial = (*selected[:index], node, *selected[index+1:])
                while trial:
                    trial_work, reads = row_cache_work(lowerer, trial)
                    useful = tuple(n for n in trial if reads[n])
                    if useful == trial:
                        break
                    trial = useful
                if not trial:
                    continue
                trial_slots = len(set(row_cache_storage(lowerer, trial, enabled=True)))
                if trial_slots > slots:
                    continue
                # A cheap arithmetic saving alone can lengthen live ranges and
                # regress. Require a capacity win or less existing costly math.
                if (trial_slots >= slots
                        and not any(trial_work[op] < work[op] for op in _MATH)):
                    continue
                if (all(count <= best[op] for op, count in trial_work.items())
                        and any(trial_work[op] < best[op] for op in POINTWISE - {'after', 'broadcast_to'})):
                    winner, best = trial, trial_work
        if winner == selected:
            break
        selected, work = winner, best
    return selected
