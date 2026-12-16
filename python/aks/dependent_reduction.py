"""Metadata-gated dependency-aware FP32 reductions on the shared graph runtime."""
from dataclasses import replace
import math

from .ir import select
from .composition import CompositionPlan, ExpressionStage
from .group import KernelGroup
from .ir import Kernel, input_tensor
from .partition import POINTWISE
from .transforms import common_subexpressions


def dependent_reduction_plan(kernel, schedule, *, compiler, target, backend, workers):
    if (not 16 <= workers <= 32 or schedule is None or schedule.threads != 1
            or schedule.matrix_engine != 'sve' or schedule.math_mode != 'strict'
            or target.sve_bits != 512 or any(n.dtype.value != 'f32' for n in kernel.outputs)
            or any(math.prod(n.shape) != 1 for n in kernel.outputs)):
        return None
    reductions = [n for n in kernel.nodes if n.op in ('sum', 'max', 'min')]
    if (len(reductions) < 2 or any(n.op == 'sum' and dict(n.attrs).get('order') != 'reassociated'
                                   for n in reductions)):
        return None
    allowed = (POINTWISE - {'after'}) | {'input', 'constant', 'index', 'reshape', 'transpose', 'sum', 'max', 'min'}
    if any(n.op not in allowed for n in kernel.nodes):
        return None
    lanes = target.sve_bits // 32
    schedule = replace(schedule, tile=(1, 4 * lanes, 1))
    floor = max(1048576, 2048 * lanes * workers)
    replacements, producers = {}, []

    def rewrite(node, mapping):
        if node not in mapping:
            args = tuple(rewrite(a, mapping) for a in node.args)
            mapping[node] = node if args == node.args else replace(node, args=args)
        return mapping[node]

    def reduce(source, node, axis=-1):
        return source.sum(axis, order='reassociated') if node.op == 'sum' else getattr(source, node.op)(axis)

    def extrema(a, b, operation):
        # Preserve NaNs and the IEEE signed-zero tie, unlike a plain comparison.
        if operation == 'max':
            zero = select(a.eq(0), a + b, b)
            return select(a.ne(a), a, select(a > b, a, select(a < b, b, zero)))
        zero = select(a.eq(0), -((-a) + (-b)), b)
        return select(a.ne(a), a, select(a < b, a, select(a > b, b, zero)))

    for original in reductions:
        node = rewrite(original, dict(replacements))
        source = node.args[0]
        if source.dtype.value != 'f32' or any(type(n) is not int for n in source.shape):
            return None
        reassociated = node.op != 'sum' or dict(node.attrs).get('order') == 'reassociated'
        if len(source.shape) == 1 and source.shape[0] >= floor and reassociated:
            chunk = source.shape[0] // workers // lanes * lanes
            end = workers * chunk
            prefix = source if end == source.shape[0] else source[:end]
            partial = reduce(prefix.reshape(workers, chunk), node, 1)
            producers.append((partial, replace(schedule, threads=workers, task_rows=1,
                                               task_axis=0, task_policy='static')))
            value = reduce(partial, node)
            if end != source.shape[0]:
                tail = reduce(source[end:], node)
                producers.append((tail, schedule))
                value = value + tail if node.op == 'sum' else extrema(value, tail, node.op)
            if node.shape:
                value = value.reshape(node.shape)
            producers.append((value, schedule))
            replacements[original] = value
        elif (len(source.shape) == 2 and node.attr('axis') == 1
              and source.shape[0] >= workers and math.prod(source.shape) >= floor):
            rows = (source.shape[0] + workers - 1) // workers
            producers.append((node, replace(schedule, threads=workers, task_rows=rows,
                                            task_axis=0, task_policy='static')))
            replacements[original] = node
        elif math.prod(node.shape) == 1 and math.prod(source.shape) > 64:
            producers.append((node, schedule))
            replacements[original] = node
    if not any(policy.threads > 1 for _, policy in producers):
        return None
    graph = Kernel(kernel.name, tuple(rewrite(n, dict(replacements)) for n in kernel.outputs),
                   locations=kernel.locations)
    indices = {n: i for i, n in enumerate(graph.nodes)}
    bindings = {n.attr('name'): indices[n] for n in graph.inputs}
    stages, materialized = [], {}
    def publish(outputs, policy):
        child = Kernel(kernel.name + '_stage_' + str(len(stages)),
                       tuple(rewrite(n, dict(materialized)) for n in outputs), locations=kernel.locations)
        child = common_subexpressions(child)
        stages.append(ExpressionStage(child, policy,
            tuple((n.attr('name'), bindings[n.attr('name')]) for n in child.inputs),
            tuple(indices[n] for n in outputs)))
        for n in outputs:
            name = '_aks_reduction_' + str(indices[n])
            while name in bindings:
                name += '_'
            bindings[name] = indices[n]
            materialized[n] = input_tensor(name, n.shape, n.dtype)
    for node, policy in producers:
        if node in indices and node not in materialized:
            publish((node,), policy)
    # A root already published cannot be published again into the same storage.
    if any(n in materialized for n in graph.outputs):
        return None
    publish(graph.outputs, schedule)
    group = KernelGroup(graph.name + '_composition', tuple(s.kernel for s in stages))
    try:
        estimate = compiler.inspect_group(group, schedules=tuple(s.schedule for s in stages),
                                         backend=backend, target=target, workers=workers)
    except (ValueError, NotImplementedError):
        return None
    # Whole-team phases run in declaration order and can reuse their scratch.
    dependencies = tuple((i, i + 1) for i in range(len(stages) - 1))
    plan = CompositionPlan(graph, tuple(stages), estimate, backend, target,
                           dependencies=dependencies, _reuse_scratch=True)
    return plan if plan.workspace_bytes <= 1 << 30 else None
