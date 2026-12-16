"""Rejected experiment: signed dense reads without whole-input preparation."""
import math

from aks.access_analysis import AccessAnalysis, bounded_axis_requirements, contiguous_axis_requirements
from aks.guarded_program import guarded_program


def read_requirements(kernel):
    outputs = kernel.outputs
    if (not 1 <= len(outputs) <= 4 or len(kernel.nodes) > 64 or
            any(node.op not in {'sum', 'min', 'max'} or
                dict(node.attrs).get('order') == 'reassociated' for node in outputs)):
        return None
    shape, axis = outputs[0].args[0].shape, outputs[0].attr('axis')
    if (not math.prod(shape) or shape[axis] <= 1 or
            any(node.args[0].shape != shape or node.attr('axis') != axis for node in outputs)):
        return None
    analysis, reads = AccessAnalysis(), []
    for node in outputs:
        access = analysis.reads(node.args[0])
        if access is None: return None
        reads.extend(access)
    reads = tuple(dict.fromkeys(reads))
    bounded = bounded_axis_requirements(reads, axis, 1)
    if not bounded or len(bounded) > 8: return None
    return reads, bounded, contiguous_axis_requirements(reads, axis)


def lower_signed_reductions(original, fallback):
    if (original.region_plan or original.buffer_refs or
            original.schedule.vector_loop != 'masked'):
        return fallback
    facts = read_requirements(original.kernel)
    if facts is None: return fallback
    reads, bounded, contiguous = facts
    guard = []
    signed = original.const(guard, True, 'bool')
    for leaf, axis, low, high in bounded:
        stride = original.emit(guard, 'stride', 'i64', slot=original.strides[leaf] + axis)
        lower = original.binary(guard, 'ge', stride, original.const(guard, low), 'bool')
        upper = original.binary(guard, 'le', stride, original.const(guard, high), 'bool')
        valid = original.emit(guard, 'logical_and', 'bool', lower, upper)
        signed = original.emit(guard, 'logical_and', 'bool', signed, valid)
    ordinary = original.const(guard, contiguous is not None, 'bool')
    for leaf, axis, step in contiguous or ():
        stride = original.emit(guard, 'stride', 'i64', slot=original.strides[leaf] + axis)
        matches = original.binary(guard, 'eq', stride, original.const(guard, step), 'bool')
        ordinary = original.emit(guard, 'logical_and', 'bool', ordinary, matches)
    different = original.emit(guard, 'logical_not', 'bool', ordinary)
    use_direct = original.emit(guard, 'logical_and', 'bool', signed, different)
    use_fallback = original.emit(guard, 'logical_not', 'bool', use_direct)
    alternate = type(original)(original.kernel, original.schedule, original.target)
    alternate.counter = original.counter
    alternate.direct_read_views = frozenset(read.node for read in reads)
    from aks.sve_reduction_group import reduction_groups, lower_reduction_group
    nodes = [node for node in alternate.kernel.nodes if node.op in {'sum', 'min', 'max'}]
    body = []
    for group in reduction_groups(nodes, alternate.materialized):
        body += [alternate.workspace_begin(node) for node in group]
        if len(group) > 1:
            body += lower_reduction_group(alternate, group, independent=False)
        else:
            node = group[0]
            body += alternate.horizontal(node) if node.dtype.floating else alternate.integer_horizontal(node)
    for index, node in enumerate(alternate.kernel.outputs):
        body += alternate.output(node, index)
    direct = alternate.make_program(body, access_guard=(guard, use_direct))
    original.counter = alternate.counter
    return guarded_program(fallback, direct, guard, use_direct, use_fallback)
