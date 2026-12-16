"""Vectorize independent outputs of nonterminal-axis reductions."""

import math

from .lowering import Instruction, reduction_identity
from .predicate_bounds import recorded


def independent_reduction(node):
    if node.op not in {'sum', 'max', 'min'}:
        return False
    source = node.args[0]
    return (node.attr('axis') < len(source.shape) - 1
            and source.shape[-1] > 1
            and not (len(source.shape) == 2 and node.dtype.floating))


def scalar_stream_sum(d):
    """Reduce a pointwise FP32 stream directly into its single public value."""
    if len(d.kernel.outputs) != 1 or d.region_plan or d.buffer_refs or not d.region_vectorize:
        return None
    root = d.kernel.outputs[0]
    if (root.op != 'sum' or root.dtype.value != 'f32' or dict(root.attrs).get('order') != 'reassociated'
            or math.prod(root.shape) != 1 or d.schedule.vector_loop != 'masked'
            or set(d.materialized) != {root} or not d.kernel.inputs):
        return None
    term, axis = root.args[0], root.attr('axis')
    if (axis != len(term.shape) - 1 or term.shape[axis] < d.schedule.tile[1]
            or any(n.op not in {'input', 'constant', 'add', 'sub', 'mul', 'abs'}
                   or n.dtype.value != 'f32' or (n.shape != term.shape and (n.shape or n.op == 'input'))
                   for n in d.kernel.nodes if n is not root)):
        return None
    # Keep the existing reduction tree, contraction policy and contiguous
    # prefetch schedule. The other layout reads each input at its actual stride.
    bindings = {(n, axis) for n in d.kernel.inputs}
    guards, contiguous = [], None
    for n in d.kernel.inputs:
        guard = d.direct_view(n, axis, guards)
        contiguous = guard if contiguous is None else d.binary(guards, 'and', contiguous, guard, 'bool')
    previous = getattr(d, 'direct_read_views', ()), getattr(d, 'contiguous_fp32_reads', ())
    paths = []
    try:
        d.direct_read_views = set(d.kernel.inputs)
        for dense in (True, False):
            d.contiguous_fp32_reads = bindings if dense else ()
            block = []
            zero = d.const(block, 0)
            total = d.reassociated_sum(root, (zero,) * len(root.shape), block)
            block.append(Instruction('store', args=(zero, total), attrs={'output': 0}))
            paths.append(block)
    finally:
        d.direct_read_views, d.contiguous_fp32_reads = previous
    d.workspace_buffers.clear()
    strided = d.emit(guards, 'logical_not', 'bool', contiguous)
    return d.make_program(guards + [Instruction('if', args=(contiguous,), body=paths[0]),
                                    Instruction('if', args=(strided,), body=paths[1])], workspace_bytes=0)


def layout_guarded_reductions(lowerer):
    outputs = lowerer.kernel.outputs
    if not outputs or any(not independent_reduction(node) for node in outputs):
        return None
    source, axis = outputs[0].args[0], outputs[0].attr('axis')
    if (source.op != 'input' or any(node.args[0] is not source or node.attr('axis') != axis for node in outputs)
            or any(node.op not in {'input', 'sum', 'max', 'min'} for node in lowerer.kernel.nodes)
            or not math.prod(source.shape) or source.shape[axis] <= 1):
        return None
    guard = []
    use_horizontal = lowerer.direct_view(source, axis, guard)
    use_independent = lowerer.emit(guard, 'logical_not', 'bool', use_horizontal)
    reductions = [node for node in lowerer.kernel.nodes if node.op in {'sum', 'max', 'min'}]

    def computation(independent):
        from .sve_reduction_group import reduction_groups, lower_reduction_group
        body = []
        for group in reduction_groups(reductions, lowerer.materialized):
            node = group[0]
            body += [lowerer.workspace_begin(member) for member in group]
            if len(group) > 1:
                body += lower_reduction_group(lowerer, group, independent=independent)
            elif independent:
                body += lower_independent_reduction(lowerer, node)
            else:
                body += lowerer.horizontal(node) if node.dtype.floating else lowerer.integer_horizontal(node)
        for output_id, node in enumerate(outputs):
            body += lowerer.output(node, output_id)
        return body

    horizontal = computation(False)
    horizontal_setup = lowerer.packing()
    packed = lowerer.packed_views.get((source, axis))
    if packed is not None:
        base, _, _ = packed
        # Both branches finish before returning. Reuse pinned scratch when
        # packing is needed; direct-only reads have no buffer to alias.
        required = 4 * math.prod(source.shape)
        if lowerer.workspace_buffers[base * 4]['size'] < required:
            raise AssertionError('reduction branch scratch is too small')
        lowerer.packed_views = {(source, len(source.shape) - 1):
                                (base, tuple(range(len(source.shape))), 0)}
    lowerer.preparations = []
    independent = computation(True)
    independent_setup = lowerer.packing()
    # Preparation belongs inside its live stride guard, not an unconditional
    # shared producer. Each branch keeps its own SSA definitions with its uses.
    lowerer.preparations = []
    return lowerer.make_program([
        Instruction('if', args=(use_horizontal,), body=horizontal_setup + horizontal),
        Instruction('if', args=(use_independent,), body=independent_setup + independent)], guard)


def lower_direct_reduction(lowerer):
    """Stream a single terminal reduction into its caller's contiguous output."""
    outputs = lowerer.kernel.outputs
    if len(outputs) != 1 or not lowerer.region_vectorize or lowerer.schedule.output_layout == 'strided':
        return None
    root = outputs[0]
    nodes = lowerer.kernel.nodes
    if (not independent_reduction(root) or nodes[-1] is not root
            or root.dtype.value not in ('f32', 'i32') or set(lowerer.materialized) != {root}):
        return None
    from .sve_reduction_group import _PURE
    pure = _PURE | {'take', 'bounds_check', 'assertion', 'after'}
    if any(node.op not in pure for node in nodes[:-1]):
        return None
    base, _ = lowerer.materialized[root]
    if set(lowerer.workspace_buffers) != {base} or lowerer.preparations:
        return None
    del lowerer.materialized[root], lowerer.reductions[root], lowerer.workspace_buffers[base]
    lowerer.workspace_bytes = lowerer.workspace_floats = 0
    source = root.args[0]
    body = lowerer.materialize_nodes(nodes[:-1], outputs=(source,))
    body += lower_independent_reduction(lowerer, root, output_id=0)
    return lowerer.make_program(body, lowerer.packing())


@recorded
def lower_independent_reduction(lowerer, node, *, output_id=None):
    from .sve_column_interleave import lower
    interleaved = lower(lowerer, (node,)) if output_id is None else None
    if interleaved is not None:
        return interleaved
    from .reduction_traversal import independent_traversal
    source, axis = node.args[0], node.attr('axis')
    shape = source.shape
    traversal = independent_traversal(shape, axis)
    independent = traversal.prefix_shape
    width, length = traversal.width, shape[axis]
    if not math.prod(independent):
        return []
    floating = node.dtype.floating
    scalar, vector = ('f32', 'vf32') if floating else ('i32', 'vi32')
    splat = 'arm_splat' if floating else 'arm_splat_i32'
    rows, chunks, inner = [], [], []
    line, chunk, position = (lowerer.value('i64') for _ in range(3))
    col = lowerer.binary(chunks, 'mul', chunk, lowerer.const(chunks, lowerer.lanes))
    predicate = lowerer.emit(chunks, 'arm_predicate', 'vpred',
                            lowerer.binary(chunks, 'sub', lowerer.const(chunks, width), col))
    coordinates = traversal.coordinates(lowerer.unravel(independent, line, chunks), position, col)
    initial = lowerer.emit(chunks, splat, vector,
                           lowerer.const(chunks, reduction_identity(node), scalar))
    accumulator, result = lowerer.value(vector), lowerer.value(vector)
    value = lowerer.vector_expression(source, coordinates, traversal.vector_axis,
                                     predicate, inner, {})
    if floating:
        operation = {'sum': 'add', 'max': 'maximum', 'min': 'minimum'}[node.op]
        update = lowerer.emit(inner, 'arm_' + operation, vector, predicate, accumulator, value)
    elif node.op == 'sum':
        update = lowerer.emit(inner, 'arm_integer_add', vector, predicate, accumulator, value)
    else:
        choose = lowerer.emit(inner, 'arm_integer_' + ('gt' if node.op == 'max' else 'lt'),
                              'vpred', predicate, value, accumulator)
        update = lowerer.emit(inner, 'arm_integer_select', vector, predicate, choose, value, accumulator)
    # Each lane owns one output. Its reduction coordinates retain their order.
    chunks.append(Instruction('reduce', result, (update,),
                             {'iv': position, 'acc': accumulator, 'extent': length,
                              'initial': initial}, inner))
    offset = lowerer.binary(chunks, 'add',
                           lowerer.binary(chunks, 'mul', line, lowerer.const(chunks, width)), col)
    if output_id is None:
        offset = lowerer.binary(chunks, 'add', offset,
                               lowerer.workspace_base(chunks, lowerer.materialized[node][0], unit=4))
        chunks.append(Instruction('arm_workspace_store' if floating else 'arm_workspace_store_i32',
                                  args=(predicate, offset, result)))
    else:
        from .sve_reduction import _OUTPUT_STORES
        chunks.append(Instruction(_OUTPUT_STORES[node.dtype.value], args=(predicate, offset, result),
                                  attrs={'output': output_id}))
    rows.append(Instruction('for', attrs={'iv': chunk, 'extent': (width + lowerer.lanes - 1) // lowerer.lanes},
                            body=chunks))
    return [Instruction('for', attrs={'iv': line, 'extent': math.prod(independent)}, body=rows)]
