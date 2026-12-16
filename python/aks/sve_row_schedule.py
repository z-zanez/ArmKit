"""Dependency-ready traversal groups for pure, coordinate-proven row graphs."""
from .sve_reduction_group import reduction_groups


def row_reduction_groups(lowerer):
    if not hasattr(lowerer, '_row_reduction_groups'):
        previous = tuple(group for group in reduction_groups(lowerer.kernel.nodes, lowerer.materialized)
                         if group[0].op in {'sum', 'min', 'max'})
        lowerer._row_reduction_groups = schedule_row_reductions(lowerer, previous)
    return lowerer._row_reduction_groups


def schedule_row_reductions(lowerer, previous, *, enabled=None):
    if enabled is False or len(previous) < 3:
        return previous
    from .sve_row_fusion import row_fusion_shape
    shape = row_fusion_shape(lowerer.kernel)
    if (shape is None or not shape[-1]
            or any(node.op in {'transpose', 'reshape', 'index'} or
                   (node.op == 'sum' and dict(node.attrs).get('order') == 'reassociated')
                   for node in lowerer.kernel.nodes)):
        return previous
    if enabled is None and not (
            lowerer.lanes == 16 and lowerer.schedule.tile[1] == 32
            and len(lowerer.kernel.outputs) == 1 and 128 < shape[-1] <= 4096
            and all(node.dtype.value == 'f32' for node in lowerer.kernel.nodes)):
        return previous
    reductions = tuple(node for node in lowerer.kernel.nodes if node.op in {'sum', 'min', 'max'})
    required = {}

    def collect(node):
        if node not in required:
            if node in reductions:
                required[node] = frozenset((node,))
            else:
                for arg in node.args:
                    collect(arg)
                required[node] = frozenset().union(*(required[arg] for arg in node.args))
        return required[node]

    dependencies = {node: collect(node.args[0]) for node in reductions}
    pending, ready_values, groups = list(reductions), set(), []
    while pending:
        ready = tuple(node for node in pending if dependencies[node] <= ready_values)
        if not ready:
            return previous
        choices = reduction_groups(ready, lowerer.materialized)
        # The existing grouper proves coordinate-compatible sharing and bounds
        # both accumulator count and the expression frontier. Ties stay stable.
        group = max(choices, key=len)
        groups.append(group)
        ready_values.update(group)
        pending = [node for node in pending if node not in ready_values]
    if len(groups) >= len(previous):
        return previous

    def work(plan):
        from .expression_work import expression_work
        result = expression_work((tuple(node.args[0] for node in group) for group in plan), boundaries=reductions)
        return {node: count for node, count in result.evaluations.items()
                if node.shape == shape and node.op != 'constant'}

    # Fewer scans alone must not duplicate a full-row expression that the old
    # grouping already shared. Physical cache lifetimes use this same plan.
    old_work, new_work = work(previous), work(groups)
    return tuple(groups) if all(count <= old_work.get(node, 0) for node, count in new_work.items()) else previous
