"""Layout-driven traversal with an unchanged, finalized fallback program."""
import math

from .access_analysis import AccessAnalysis, contiguous_axis_requirements, bounded_axis_requirements
from .reduction_traversal import independent_traversal


def streamed_byte_inputs(kernel):
    """Avoid a widened panel when a permuted reduction streams its byte input once."""
    if len(kernel.outputs) != 1:
        return ()
    root = kernel.outputs[0]
    if root.op != 'sum' or root.dtype.value != 'i32':
        return ()
    source = root.args[0]
    if len(source.shape) == 2 and root.attr('axis') == 0:
        from .sve_byte_dot import operands
        dot = operands(kernel)
        if dot is not None:
            matrix, vector, _, _ = dot
            return frozenset((matrix[0], vector[0]))
    if (len(source.shape) < 2 or root.attr('axis') != len(source.shape) - 1
            or not any(leaf.dtype.value in {'u8', 'i8'} for leaf in kernel.inputs)):
        return ()
    facts = traversal_requirements(kernel)
    if facts is None:
        return ()
    _, reads, _, _ = facts
    byte_reads = [r for r in reads if r.view.leaf.dtype.value in {'u8', 'i8'}]
    if len({r.view.leaf for r in byte_reads}) != len(byte_reads):
        return ()
    # Require a full, one-to-one permutation with an independent output axis
    # contiguous on the physical input. This also proves a traversal exists
    # that reads the matrix directly without first transposing it into scratch.
    for read in byte_reads:
        leaf = read.view.leaf
        axes = tuple(a.input_axis for a in read.axes)
        if (len(axes) == len(leaf.shape) and set(axes) == set(range(len(axes)))
                and axes[-1] != len(axes) - 1 and all(a.multiplier == 1 for a in read.axes)
                and all(source.shape[i] == leaf.shape[j] for i, j in enumerate(axes))):
            return frozenset(r.view.leaf for r in byte_reads)
    return ()


def traversal_requirements(kernel, *, stride_limit=None):
    outputs = kernel.outputs
    if (not outputs or len(kernel.nodes) > 64 or
            any(node.op not in {'sum', 'min', 'max'} or
                dict(node.attrs).get('order') == 'reassociated' for node in outputs)):
        return None
    shape, axis = outputs[0].args[0].shape, outputs[0].attr('axis')
    if (len(shape) < 2 or not math.prod(shape) or shape[axis] <= 1 or
            any(node.args[0].shape != shape or node.attr('axis') != axis for node in outputs)):
        return None
    traversal = independent_traversal(shape, axis)
    if traversal.width <= 1:
        return None
    analysis, reads = AccessAnalysis(), []
    for node in outputs:
        source_reads = analysis.reads(node.args[0])
        if source_reads is None:
            return None
        reads.extend(source_reads)
    reads = tuple(dict.fromkeys(reads))
    independent = (contiguous_axis_requirements(reads, traversal.vector_axis) if stride_limit is None else
                   bounded_axis_requirements(reads, traversal.vector_axis, stride_limit))
    horizontal = contiguous_axis_requirements(reads, axis)
    if not independent or len(independent) > 8 or horizontal == ():
        return None
    return traversal, reads, independent, horizontal


def lower_layout_reductions(lowerer, fallback, *, stride_limit=None):
    """Compare legal traversal directions using immutable, live descriptors.

    Input views, numerical order and the original fallback remain intact.
    """
    facts = traversal_requirements(lowerer.kernel, stride_limit=stride_limit)
    if (facts is None or lowerer.region_plan or lowerer.buffer_refs or
            lowerer.schedule.vector_loop != 'masked'):
        return None
    _, reads, independent, horizontal = facts
    guard = []

    def all_contiguous(requirements):
        if requirements is None:
            return lowerer.const(guard, False, 'bool')
        result = lowerer.const(guard, True, 'bool')
        for leaf, axis, expected in requirements:
            stride = lowerer.emit(guard, 'stride', 'i64', slot=lowerer.strides[leaf] + axis)
            condition = lowerer.binary(guard, 'eq', stride, lowerer.const(guard, expected), 'bool')
            result = lowerer.emit(guard, 'logical_and', 'bool', result, condition)
        return result

    if stride_limit is None:
        use_independent = all_contiguous(independent)
    else:
        use_independent = lowerer.const(guard, True, 'bool')
        for leaf, axis, low, high in independent:
            stride = lowerer.emit(guard, 'stride', 'i64', slot=lowerer.strides[leaf] + axis)
            lower = lowerer.binary(guard, 'ge', stride, lowerer.const(guard, low), 'bool')
            upper = lowerer.binary(guard, 'le', stride, lowerer.const(guard, high), 'bool')
            condition = lowerer.emit(guard, 'logical_and', 'bool', lower, upper)
            use_independent = lowerer.emit(guard, 'logical_and', 'bool', use_independent, condition)
    not_horizontal = lowerer.emit(guard, 'logical_not', 'bool', all_contiguous(horizontal))
    use_independent = lowerer.emit(guard, 'logical_and', 'bool', use_independent, not_horizontal)
    use_fallback = lowerer.emit(guard, 'logical_not', 'bool', use_independent)
    from .sve_reduction_group import reduction_groups, lower_reduction_group
    from .sve_axis_reduction import lower_independent_reduction
    reductions = [node for node in lowerer.kernel.nodes if node.op in {'sum', 'min', 'max'}]

    def computation():
        body = []
        for group in reduction_groups(reductions, lowerer.materialized):
            node = group[0]
            body += [lowerer.workspace_begin(member) for member in group]
            if len(group) > 1:
                body += lower_reduction_group(lowerer, group, independent=True)
            else:
                body += lower_independent_reduction(lowerer, node)
        for index, node in enumerate(lowerer.kernel.outputs):
            body += lowerer.output(node, index)
        return body

    saved = getattr(lowerer, 'direct_read_views', ())
    lowerer.direct_read_views = frozenset(read.node for read in reads)
    try:
        alternate = lowerer.make_program(computation(), access_guard=(guard, use_independent))
    finally:
        lowerer.direct_read_views = saved
    from .guarded_program import guarded_program
    return guarded_program(fallback, alternate, guard, use_independent, use_fallback)


def contiguous_lowering(original, fallback_lowering):
    """Add a traversal only when it differs from the existing output-axis path."""
    outputs = original.kernel.outputs
    if (not outputs or outputs[0].op not in {'sum', 'min', 'max'}
            or outputs[0].attr('axis') != len(outputs[0].args[0].shape)-1
            or original.region_plan or original.buffer_refs
            or original.schedule.vector_loop != 'masked'
            or traversal_requirements(original.kernel) is None):
        return fallback_lowering()
    fallback = fallback_lowering()
    alternate = type(original)(original.kernel, original.schedule, original.target)
    alternate.direct_byte_sources = getattr(original, 'direct_byte_sources', ())
    alternate.counter = original.counter
    program = lower_layout_reductions(alternate, fallback)
    original.counter = alternate.counter
    return fallback if program is None else program


def optimize_lowering(original, fallback_lowering):
    """Recover short affine views without changing ordinary traversal paths."""
    original.direct_byte_sources = streamed_byte_inputs(original.kernel)
    fallback = contiguous_lowering(original, fallback_lowering)
    if (original.region_plan or original.buffer_refs or
            original.schedule.vector_loop != 'masked'):
        return fallback
    from .sve_byte_dot import guarded
    dotted = guarded(original, fallback)
    if dotted is not None:
        return dotted
    facts = traversal_requirements(original.kernel, stride_limit=4)
    if facts is None:
        return fallback
    traversal, reads, _, _ = facts
    increments = [read.axes[traversal.vector_axis].multiplier for read in reads
                  if not read.axes[traversal.vector_axis].constant]
    # A new branch is justified only when a short affine view lost unit stride.
    if not any(1 < abs(step) <= 4 for step in increments) or any(abs(step) > 4 for step in increments):
        return fallback
    alternate = type(original)(original.kernel, original.schedule, original.target)
    alternate.direct_byte_sources = original.direct_byte_sources
    alternate.counter = original.counter
    program = lower_layout_reductions(alternate, fallback, stride_limit=4)
    original.counter = alternate.counter
    return fallback if program is None else program


def legacy_program(kernel, schedule, target):
    """Reconstruct preceding traversal code for exact exported-source validation."""
    if schedule.matrix_engine != 'sve' or schedule.vector_loop != 'masked':
        return None
    from dataclasses import replace
    if traversal_requirements(kernel, stride_limit=4) is None:
        from .pointwise_traversal import column_requirements
        from .transforms import common_subexpressions
        if column_requirements(common_subexpressions(kernel), schedule) is None:
            return None
        from .arm import _lower_sve
        return replace(_lower_sve(kernel, schedule, target, legacy_pointwise=True),
                       sve_bits=target.sve_bits)
    from .arm import _lower_pointwise_reads
    from .sve_reduction import SVEReductionLowerer

    class HistoricalLowerer(SVEReductionLowerer):
        def lower(self):
            return contiguous_lowering(self, self.lower_default)

    return replace(_lower_pointwise_reads(HistoricalLowerer, kernel, schedule, target),
                   sve_bits=target.sve_bits)
