"""Default partial/merge plans for explicitly reassociated vector sums."""
from dataclasses import replace
import math

from .composition import CompositionPlan, ExpressionStage
from .group import KernelGroup
from .ir import Kernel, input_tensor
from .partition import POINTWISE
from .transforms import common_subexpressions


def _read_streams(source):
    """Count distinct full-width FP32 views, not repeated uses of one view."""
    from .access_analysis import AccessAnalysis
    access, seen, leaves = AccessAnalysis(), set(), set()

    def visit(node):
        if node in seen:
            return
        seen.add(node)
        if access.view(node) is not None:
            if node.shape == source.shape and node.dtype.value == 'f32':
                leaves.add(node)
            return
        for child in node.args:
            visit(child)

    visit(source)
    return max(1, len(leaves))


def default_reduction_plan(kernel, schedule, *, compiler, target, backend, workers):
    """Use existing graph dispatch; ordered sums never enter this transform."""
    from .scoped_math import product_sum
    if (workers <= 1 or schedule is None or schedule.threads != 1
            or schedule.matrix_engine != 'sve'
            or (schedule.math_mode != 'strict' and not product_sum(kernel))
            or not target.sve_bits):
        return None
    reductions = [node for node in kernel.nodes if node.op == 'sum']
    if len(reductions) > 1:
        from .dependent_reduction import dependent_reduction_plan
        plan = dependent_reduction_plan(kernel, schedule, compiler=compiler,
            target=target, backend=backend, workers=workers)
        if plan is not None:
            return plan
    if len(reductions) != 1:
        return None
    reduction = reductions[0]
    source = reduction.args[0]
    if (dict(reduction.attrs).get('order') != 'reassociated' or reduction.dtype.value != 'f32'
            or len(source.shape) != 1 or type(source.shape[0]) is not int
            or any(math.prod(node.shape) != 1 for node in kernel.outputs)):
        return None
    allowed = (POINTWISE - {'after'}) | {'input', 'constant', 'index', 'transpose', 'reshape', 'sum'}
    if any(node.op not in allowed for node in kernel.nodes):
        return None
    lanes = target.sve_bits // 32
    size = source.shape[0]
    # Preserve small-team startup thresholds; wide teams count input reads.
    streams = (_read_streams(source) if workers >= 32 and schedule.math_mode == 'fast'
               and product_sum(kernel) else 1)
    if size < 65536 or size * streams < 2048 * lanes * workers:
        # Read-heavy sums can amortize a small team before a wide team pays off.
        # Keep previously admitted wide plans and small worker budgets unchanged.
        if (workers < 32 or size < max(65536, 2048 * lanes * 8)
                or size * _read_streams(source) < 32768 * lanes):
            return None
        workers = 8
    # Complete vector-sized chunks run independently. A separate short tail
    # avoids padding source data or dropping elements from irregular extents.
    chunk = size // workers // lanes * lanes
    full = workers * chunk
    prefix = source if full == size else source[:full]
    partial_kernel = common_subexpressions(Kernel(kernel.name + '_partials',
        prefix.reshape(workers, chunk).sum(1, order='reassociated'), locations=kernel.locations))
    partial = partial_kernel.outputs[0]
    value = partial.sum(order='reassociated')
    producers = [(partial_kernel, replace(schedule, threads=workers,
                                        task_rows=1, task_axis=0, task_policy='static'))]
    if full != size:
        tail_kernel = common_subexpressions(Kernel(kernel.name + '_tail',
            source[full:].sum(order='reassociated'), locations=kernel.locations))
        producers.append((tail_kernel, schedule))
        value = value + tail_kernel.outputs[0]
    if reduction.shape:
        value = value.reshape(reduction.shape)

    memo = {reduction: value}
    def rewrite(node, mapping):
        if node not in mapping:
            args = tuple(rewrite(arg, mapping) for arg in node.args)
            mapping[node] = node if args == node.args else replace(node, args=args)
        return mapping[node]

    graph = Kernel(kernel.name, tuple(rewrite(node, memo) for node in kernel.outputs),
                   locations=kernel.locations)
    indices = {node: index for index, node in enumerate(graph.nodes)}
    bindings = {node.attr('name'): indices[node] for node in graph.inputs}
    stages, replacements = [], {}
    for child, policy in producers:
        output = child.outputs[0]
        stages.append(ExpressionStage(child, policy,
            tuple((node.attr('name'), bindings[node.attr('name')]) for node in child.inputs),
            (indices[output],)))
        name = '_aks_partial_' + str(indices[output])
        while name in bindings:
            name += '_'
        bindings[name] = indices[output]
        replacements[output] = input_tensor(name, output.shape, output.dtype)
    merge = Kernel(kernel.name + '_merge', tuple(rewrite(node, replacements) for node in graph.outputs),
                   locations=kernel.locations)
    stages.append(ExpressionStage(merge, replace(schedule, math_mode='strict'),
        tuple((node.attr('name'), bindings[node.attr('name')]) for node in merge.inputs),
        tuple(indices[node] for node in graph.outputs)))
    group = KernelGroup(graph.name + '_composition', tuple(stage.kernel for stage in stages))
    try:
        estimate = compiler.inspect_group(group, schedules=tuple(stage.schedule for stage in stages),
            backend=backend, target=target, workers=workers)
    except (ValueError, NotImplementedError):
        return None
    plan = CompositionPlan(graph, tuple(stages), estimate, backend, target)
    return plan if plan.workspace_bytes <= 1 << 30 else None
