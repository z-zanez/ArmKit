"""Guarded contiguous row-axis traversal for private FP32 SVE producers."""

from dataclasses import replace

from .lowering import Instruction


def column_pointwise_views(kernel, schedule):
    if (schedule.matrix_engine != 'sve' or schedule.vector_loop != 'masked'
            or len(kernel.outputs) != 1):
        return None
    output = kernel.outputs[0]
    if len(output.shape) != 2 or min(output.shape) <= 1 or output.dtype.value != 'f32':
        return None
    # Keep typed/reduction lowering and grouped transcendental loops unchanged.
    allowed = {'input', 'constant', 'transpose', 'add', 'sub', 'mul', 'div',
               'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select', 'sqrt', 'abs', 'floor', 'ceil', 'trunc', 'round_even'}
    if any(node.op not in allowed or node.dtype.value not in {'f32', 'bool'}
           or (node.dtype.value == 'bool' and node.op in {'input', 'constant'})
           or (node.op == 'transpose' and node.args[0].op not in {'input', 'transpose'})
           for node in kernel.nodes):
        return None
    from .access_analysis import input_views
    return input_views(output)


def lower_column_pointwise(original, fallback, target):
    from .arm import SVEElementwiseLowerer
    from .sve_reduction import SVEReductionLowerer

    if type(original) is SVEReductionLowerer:
        from .pointwise_traversal import lower_column_expression
        return lower_column_expression(original, fallback)

    if type(original) is not SVEElementwiseLowerer or original.schedule.output_layout != 'strided':
        return fallback
    views = column_pointwise_views(original.kernel, original.schedule)
    if views is None:
        return fallback
    column = SVEElementwiseLowerer(original.kernel, original.schedule, target)
    column.counter = original.counter
    guard = []
    stride = column.emit(guard, 'stride', 'i64', slot=column.stride_count)
    use_column = column.binary(guard, 'eq', stride, column.const(guard, 1), 'bool')
    for view in views:
        if len(view.shape) == 2 and view.shape[0] > 1:
            direct = column.direct_view(view, 0, guard)
            use_column = column.binary(guard, 'and', use_column, direct, 'bool')
    use_fallback = column.emit(guard, 'logical_not', 'bool', use_column)
    m, n = column.output.shape
    rows, columns = [], []
    col, group = column.value('i64'), column.value('i64')
    row = column.binary(rows, 'mul', group, column.const(rows, column.lanes))
    remaining = column.binary(rows, 'sub', column.const(rows, m), row)
    predicate = column.emit(rows, 'arm_predicate', 'vpred', remaining)
    result = column.epilogue(column.output, row, col, predicate, None, rows, {}, vector_axis=0)
    offset = column.binary(rows, 'add', column.binary(rows, 'mul', row, column.const(rows, n)), col)
    rows.append(Instruction('arm_store', args=(predicate, offset, result),
                            attrs={'output': 0, 'vector_axis': 0}))
    columns.append(Instruction('for', attrs={'iv': group, 'extent': (m + column.lanes - 1) // column.lanes}, body=rows))
    body = [Instruction('for', attrs={'iv': col, 'extent': n}, body=columns)]
    program = column.make_program(column.prologue + body)
    if program.workspace_bytes or program.setup or program.preparations:
        raise AssertionError('column pointwise traversal must not prepare inputs')
    # Fallback storage is retained for live stride changes. Its preparations may
    # not be published as unconditional shared work outside the dispatch guard.
    return replace(fallback,
        setup=guard,
        body=[Instruction('if', args=(use_column,), body=program.body),
              Instruction('if', args=(use_fallback,), body=fallback.setup + fallback.body)],
        preparations=())
