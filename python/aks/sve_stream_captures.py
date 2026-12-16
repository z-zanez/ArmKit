"""Borrow immutable loop inputs consumed through indexed reads."""
from contextlib import contextmanager


def _iteration_row(index, width, iteration):
    if index.op != 'add':
        return None
    start, columns = index.args
    if (columns.op != 'arange' or columns.attr('start') != 0 or columns.attr('stop') != width
            or columns.attr('step') != 1 or start.op != 'mul'):
        return None
    row, scale = start.args
    if scale.op != 'constant' or scale.attr('value') != width:
        return None
    # The source frontend may retain the normalized induction expression.
    while row.op in {'add', 'mul'}:
        left, right = row.args
        if right.op != 'constant' or right.attr('value') != (0 if row.op == 'add' else 1):
            return None
        row = left
    return row if row is iteration else None


def read(lowerer, node, coordinates, axis, predicate, body):
    match = getattr(lowerer, '_stream_rows', {}).get(node)
    if match is None:
        return None
    source, iteration = match
    from .sve_half_memory import load_view
    row = lowerer.cast(body, lowerer.expression(iteration, (), body, {}), 'i64')
    return load_view(lowerer, source, (row, coordinates[0]), 1 if axis == 0 else -1, predicate, body)


def _stream_reads(parameter, uses, outputs, iteration):
    """Every use must read precisely the current row of this immutable matrix."""
    height, width = parameter.shape
    reads = set()
    if parameter in outputs:
        return reads
    for view in uses.get(parameter, ()):
        if view in outputs or view.op != 'reshape' or view.shape != (height * width,):
            return set()
        for user in uses.get(view, ()):
            if user.op != 'gather' or user.shape != (width,):
                return set()
            source, index, mask, fallback = user.args
            if (source is not view or mask.op != 'constant' or mask.attr('value') is not True
                    or fallback.op != 'constant' or fallback.attr('value') != 0
                    or _iteration_row(index, width, iteration) is None):
                return set()
            reads.add(user)
    return reads


@contextmanager
def bind_stream_inputs(lowerer, loop):
    region = lowerer.loop_body(loop)
    captured = {}
    rows = {}
    count = loop.attr('state_count')
    # A mutable reference could change an input after the original snapshot.
    # Limit borrowing to flat, purely functional regions.
    trips = loop.args[0]
    if (lowerer.region_vectorize and trips.op == 'constant'
            and not any(n.op == 'buffer_input' for n in lowerer.kernel.inputs)
            and not any(n.op in {'conditional_result', 'while_result', 'loop_result'}
                        or n.op.startswith('memory_') for n in region.nodes)):
        uses = {}
        for node in region.nodes:
            for arg in node.args:
                uses.setdefault(arg, []).append(node)
        iteration = next((p for p in region.inputs if p.attr('name') == 'iteration'), None)
        for parameter in region.inputs:
            name = parameter.attr('name')
            if (not name.startswith('capture_') or len(parameter.shape) != 2
                    or parameter.dtype.value not in {'f32', 'f16', 'bf16'}
                    or not 0 < trips.attr('value') <= parameter.shape[0]
                    or parameter.shape[0] * parameter.shape[1] >= 2**31):
                continue
            source = loop.args[1 + count + int(name[8:])]
            if (source not in lowerer.kernel.inputs or source not in lowerer.strides
                    or source in lowerer.materialized or source.op != 'input'):
                continue
            # Source row indexing lowers to a flat logical view followed by a
            # gather. Restrict to captures for which all reads go through it.
            reads = _stream_reads(parameter, uses, region.outputs, iteration)
            if reads:
                captured[parameter] = source
                rows.update({user: (source, iteration) for user in reads})
    previous = getattr(lowerer, '_stream_captures', ())
    previous_rows = getattr(lowerer, '_stream_rows', {})
    lowerer._stream_captures = captured
    lowerer._stream_rows = rows
    try:
        for parameter, source in captured.items():
            lowerer.inputs[parameter] = lowerer.inputs[source]
            lowerer.strides[parameter] = lowerer.strides[source]
        yield
    finally:
        for parameter in captured:
            del lowerer.inputs[parameter], lowerer.strides[parameter]
        lowerer._stream_captures = previous
        lowerer._stream_rows = previous_rows
