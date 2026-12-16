"""Descriptor-proved traversal for typed, pure pointwise expressions."""

from .access_analysis import AccessAnalysis, contiguous_axis_requirements
from .lowering import Instruction


def column_requirements(kernel, schedule):
    from .partition import POINTWISE

    if (schedule.output_layout != 'strided' or schedule.vector_loop != 'masked'
            or not 1 <= len(kernel.outputs) <= 8 or len(kernel.nodes) > 64):
        return None
    output = kernel.outputs[0]
    if (len(output.shape) != 2 or min(output.shape) <= 1
            or any(node.shape != output.shape for node in kernel.outputs)):
        return None
    # Keep grouped transcendental evaluation and all effect/reduction ordering.
    allowed = (POINTWISE - {'exp', 'log', 'tanh', 'sin', 'cos', 'after'}) | {
        'input', 'constant', 'arange', 'transpose', 'index'}
    if any(node.op not in allowed for node in kernel.nodes):
        return None
    analysis = AccessAnalysis()
    demands = tuple(analysis.reads(node) for node in kernel.outputs)
    if any(reads is None for reads in demands):
        return None
    reads = tuple(dict.fromkeys(read for demand in demands for read in demand))
    requirements = contiguous_axis_requirements(reads, 0)
    if requirements is None or len(requirements) > 8:
        return None
    return reads, requirements


def lower_column_expression(original, fallback):
    """Retain the finalized fallback, including all allocation and cast rules."""
    facts = column_requirements(original.kernel, original.schedule)
    if facts is None or original.region_plan or original.buffer_refs:
        return fallback
    from .guarded_program import guarded_program
    from .sve_reduction import _OUTPUT_STORES

    column = type(original)(original.kernel, original.schedule, original.target)
    column.counter = original.counter
    reads, requirements = facts
    guard = []
    stride = column.emit(guard, 'stride', 'i64', slot=column.stride_count)
    condition = column.binary(guard, 'eq', stride, column.const(guard, 1), 'bool')
    for index in range(1, len(column.kernel.outputs)):
        stride = column.emit(guard, 'stride', 'i64', slot=column.stride_count + 2 * index)
        direct = column.binary(guard, 'eq', stride, column.const(guard, 1), 'bool')
        condition = column.emit(guard, 'logical_and', 'bool', condition, direct)
    for leaf, axis, expected in requirements:
        stride = column.emit(guard, 'stride', 'i64', slot=column.strides[leaf] + axis)
        direct = column.binary(guard, 'eq', stride, column.const(guard, expected), 'bool')
        condition = column.emit(guard, 'logical_and', 'bool', condition, direct)
    opposite = column.emit(guard, 'logical_not', 'bool', condition)
    # The typed evaluator can recurse through an input transpose before loading.
    direct_views = set()
    for read in reads:
        node = read.node
        while node not in direct_views:
            direct_views.add(node)
            if node.op not in {'index', 'transpose'}:
                break
            node = node.args[0]
    column.direct_read_views = frozenset(direct_views)
    output = column.kernel.outputs[0]
    m, n = output.shape
    rows, columns = [], []
    col, group = column.value('i64'), column.value('i64')
    row = column.binary(rows, 'mul', group, column.const(rows, column.lanes))
    remaining = column.binary(rows, 'sub', column.const(rows, m), row)
    predicate = column.emit(rows, 'arm_predicate', 'vpred', remaining)
    cache = {}
    for index, output in enumerate(column.kernel.outputs):
        value = column.vector_expression(output, (row, col), 0, predicate, rows, cache)
        offset = column.linear_offset(output.shape, (row, col), rows)
        rows.append(Instruction(_OUTPUT_STORES[output.dtype.value],
            args=(predicate, offset, value), attrs={'output': index, 'vector_axis': 0}))
    if len(column.kernel.outputs) > 1:
        from .register_pressure import acyclic_simd_liveness
        pressure = acyclic_simd_liveness(rows)
        if pressure is None or pressure['simd_values'] > 16 or pressure['predicate_values'] > 8:
            return fallback
    columns.append(Instruction('for', attrs={'iv': group,
        'extent': (m + column.lanes - 1) // column.lanes}, body=rows))
    alternate = column.make_program(
        [Instruction('for', attrs={'iv': col, 'extent': n}, body=columns)],
        access_guard=(guard, condition))
    if alternate.workspace_bytes or alternate.preparations:
        raise AssertionError('proved pointwise traversal must not prepare inputs')
    original.counter = column.counter
    return guarded_program(fallback, alternate, guard, condition, opposite)
