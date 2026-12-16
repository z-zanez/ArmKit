"""Keep terminal-axis statistics local to coordinate-proven row consumers."""

import math

from .lowering import Instruction
from .sve_reduction_group import _PURE, horizontal_values
from .sve_row_schedule import row_reduction_groups


def row_fusion_shape(kernel):
    reductions = tuple(n for n in kernel.nodes if n.op in {'sum', 'max', 'min'})
    if not reductions or len(reductions) > 8:
        return None
    allowed = (_PURE - {'index'}) | {'sum', 'max', 'min'}
    if any(n.op not in allowed for n in kernel.nodes):
        return None
    shape = reductions[0].args[0].shape
    if any(n.args[0].shape != shape or n.attr('axis') != len(shape)-1 for n in reductions):
        return None
    prefix = shape[:-1]
    if any(n.shape not in (shape, prefix, prefix + (1,)) for n in kernel.outputs):
        return None
    reduced, dependencies = frozenset(reductions), {}

    def depends(node):
        if node not in dependencies:
            dependencies[node] = node in reduced or any(depends(arg) for arg in node.args)
        return dependencies[node]

    if not any(n.shape == shape and depends(n) for n in kernel.outputs):
        return None
    row = tuple(0 if dim == 1 else ('row', i) for i, dim in enumerate(prefix))
    full = row + (0 if shape[-1] == 1 else 'column',)
    checked = {}

    def check(node, coordinates):
        coordinates = tuple(0 if dim == 1 else coordinate for dim, coordinate in zip(node.shape, coordinates))
        key = node, coordinates
        if key in checked:
            return checked[key]
        if node in reduced:
            valid = coordinates == row + ((0,) if node.attr('keepdims') else ())
        elif node.op in {'input', 'constant', 'arange'}:
            valid = True
        elif node.op == 'transpose':
            mapped = [None] * len(coordinates)
            for position, axis in enumerate(node.attr('axes')):
                mapped[axis] = coordinates[position]
            valid = check(node.args[0], tuple(mapped))
        elif node.op == 'reshape':
            source = node.args[0]
            valid = tuple(d for d in source.shape if d != 1) == tuple(d for d in node.shape if d != 1)
            if valid:
                active = iter(c for d, c in zip(node.shape, coordinates) if d != 1)
                valid = check(source, tuple(0 if d == 1 else next(active) for d in source.shape))
        else:
            valid = all(check(arg, coordinates[-len(arg.shape):] if arg.shape else ()) for arg in node.args)
        checked[key] = valid
        return valid

    for node in kernel.outputs:
        coordinates = full if node.shape == shape else row + ((0,) if node.shape == prefix + (1,) else ())
        if not check(node, coordinates):
            return None
    if not all(check(node.args[0], full) for node in reductions):
        return None
    return shape


def lower_row_fusion(lowerer, *, cache_nodes):
    """Lower a proven row-cache plan and its scalar statistics together."""
    if not cache_nodes or not lowerer.region_vectorize:
        return None
    shape = row_fusion_shape(lowerer.kernel)
    if shape is None:
        return None
    from .sve_reduction import _OUTPUT_STORES
    prefix, width = shape[:-1], shape[-1]
    if not math.prod(prefix):
        return None
    statistic_bases = {lowerer.materialized[node][0] for node in lowerer.kernel.nodes
                       if node.op in {'sum', 'min', 'max'}}
    if (set(lowerer.workspace_buffers) - statistic_bases or lowerer.packed_views
            or lowerer.preparations):
        return None
    # No addresses have been emitted yet. Keep reduction dependency metadata,
    # but allocate subsequent input packing without unused statistic slots.
    lowerer.workspace_buffers.clear()
    lowerer.workspace_bytes = lowerer.workspace_floats = 0
    body, row = [], lowerer.value('i64')
    coordinates = lowerer.unravel(prefix, row, body)
    saved = lowerer.region_values.copy()
    from .sve_row_preparation import row_input_preparation
    saved_preparation = getattr(lowerer, 'row_input_preparation', None)
    preparation = row_input_preparation(lowerer, shape, coordinates, cache_nodes=cache_nodes)
    from .sve_row_cache import RowCache
    row_cache = RowCache(lowerer, shape, cache_nodes)
    try:
        lowerer.row_input_preparation = preparation
        if preparation is not None:
            preparation.prepare(body)
        row_cache.install()
        for group in row_reduction_groups(lowerer):
            node = group[0]
            if node.op not in {'sum', 'min', 'max'}:
                continue
            with row_cache.consumer(tuple(n.args[0] for n in group)):
                if (len(group) == 1 and node.op == 'sum' and node.dtype.floating
                        and dict(node.attrs).get('order') == 'reassociated'):
                    logical = coordinates + ((lowerer.const(body, 0),) if node.attr('keepdims') else ())
                    results = (lowerer.reassociated_sum(node, logical, body),)
                else:
                    results = horizontal_values(lowerer, group, coordinates, body)
            lowerer.region_values.update(zip(group, results))
        for output_id, node in enumerate(lowerer.kernel.outputs):
            columns = []
            full_output = node.shape == shape
            anchor = lowerer.output_strategy(node) if full_output else None
            if anchor is not None:
                with row_cache.consumer((node,)):
                    body += lowerer.grouped_output(node, output_id, anchor, row_index=row)
                continue
            chunk = lowerer.value('i64')
            col = lowerer.binary(columns, 'mul', chunk, lowerer.const(columns, lowerer.lanes)) if full_output else lowerer.const(columns, 0)
            count = lowerer.binary(columns, 'sub', lowerer.const(columns, width), col) if full_output else lowerer.const(columns, 1)
            predicate = lowerer.emit(columns, 'arm_predicate', 'vpred', count)
            indices = (coordinates + (col,) if full_output else coordinates +
                       ((lowerer.const(columns, 0),) if node.shape == prefix + (1,) else ()))
            with row_cache.consumer((node,)):
                value = lowerer.vector_expression(node, indices, len(shape)-1 if full_output else -1,
                                                 predicate, columns, {})
            offset = (lowerer.binary(columns, 'add', lowerer.binary(columns, 'mul', row, lowerer.const(columns, width)), col)
                      if full_output else row)
            columns.append(Instruction(_OUTPUT_STORES[node.dtype.value], args=(predicate, offset, value),
                                       attrs={'output': output_id}))
            if full_output:
                body.append(Instruction('for', attrs={'iv': chunk, 'extent': (width + lowerer.lanes-1)//lowerer.lanes}, body=columns))
            else:
                body += columns
    finally:
        row_cache.restore()
        lowerer.region_values = saved
        lowerer.row_input_preparation = saved_preparation
    attrs = {'iv': row, 'extent': math.prod(prefix)}
    if cache_nodes:
        attrs['row_cache_slots'] = len(cache_nodes)
    setup = lowerer.packing()
    if preparation is not None:
        attrs['row_input_slots'] = len(preparation.bases)
        setup = preparation.finish_setup() + setup
    loop = Instruction('for', attrs=attrs, body=body)
    loops = [loop]
    if preparation is not None and preparation.unswitched:
        from .loop_unswitch import unswitch_private_loop
        loops = unswitch_private_loop(lowerer, loop, preparation.loop_guard, preparation.setup) or loops
    return lowerer.make_program(loops, setup)
