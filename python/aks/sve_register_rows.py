"""Bounded row-local vector reuse across ordered reductions and consumers."""

import math

from .lowering import Instruction, reduction_identity
from .sve_row_fusion import row_fusion_shape


def register_row_shape(lowerer, *, vector_limit=4, value_limit=16):
    shape = row_fusion_shape(lowerer.kernel)
    if shape is None or not math.prod(shape):
        return None
    nodes = lowerer.kernel.nodes
    reductions = tuple(n for n in nodes if n.op in {'sum', 'min', 'max'})
    if (any(not n.dtype.floating or dict(n.attrs).get('order') == 'reassociated' for n in reductions)
            or any(n.op in {'transpose', 'reshape'} for n in nodes)):
        return None
    block = lowerer.schedule.tile[1]
    vectors = ((shape[-1] + block - 1) // block) * (block // lowerer.lanes)
    full = sum(n.shape == shape and n.op != 'constant' for n in nodes)
    # Leave room for math temporaries and scalar broadcasts in 32 SVE registers.
    if vectors > vector_limit or vectors * full > value_limit or len(nodes) > 64:
        return None
    return shape, vectors


def prime_grouped_exp(lowerer, source, chunks, width, body, *, group_limit=None):
    anchor = lowerer.group_anchor(source)
    if anchor is None or anchor.dtype.value != 'f32':
        return
    axis = len(source.shape)-1
    active = [chunk for chunk in chunks if chunk[0]+lowerer.lanes <= width
              and lowerer.group_key(anchor, chunk[1], axis) not in chunk[3]]
    if len(active) < 2:
        return
    if group_limit is not None:
        if group_limit < 2:
            raise ValueError('exp groups need at least two vectors')
        if len(active) > group_limit:
            for start in range(0, len(active), group_limit):
                prime_grouped_exp(lowerer, source, active[start:start+group_limit], width, body)
            return
    from .approximate_exp import group_for_node
    predicate = lowerer.emit(body, 'arm_full_predicate', 'vpred')
    values = [lowerer.vector_expression(anchor.args[0], indices, axis, predicate, body, cache)
              for _, indices, _, cache in active]
    results = group_for_node(anchor, lowerer, predicate, values, body)
    for (_, indices, _, cache), result in zip(active, results):
        cache[lowerer.group_key(anchor, indices, axis)] = result


def preferred_register_rows(lowerer):
    # Measured LX2 scope: normalization reuses exp across a dependent sum.
    # Ordinary moments and half conversions do not consistently repay fusion.
    if lowerer.lanes != 16 or lowerer.schedule.tile[1] != 32:
        return False
    kernel = lowerer.kernel
    if len(kernel.outputs) != 1 or any(n.dtype.value != 'f32' for n in kernel.nodes):
        return False
    output = kernel.outputs[0]
    if output.op != 'div':
        return False
    exponent, total = output.args
    if exponent.op != 'exp' or total.op != 'sum' or total.args[0] is not exponent:
        return False
    centered = exponent.args[0]
    if centered.op != 'sub':
        return False
    source, maximum = centered.args
    return (source.op == 'input' and maximum.op == 'max'
            and maximum.args[0] is source)


def lower_register_rows(lowerer, *, enabled=None, vector_limit=4, value_limit=16,
                        exp_group_limit=None, shared_predicates=False,
                        vector_max=None):
    if not lowerer.region_vectorize:
        return None
    if enabled is False or (enabled is None and not preferred_register_rows(lowerer)):
        return None
    if vector_max and not preferred_register_rows(lowerer):
        return None
    if enabled is None and lowerer.kernel.outputs[0].shape[-1] > 4*lowerer.lanes:
        if vector_max is None:
            vector_max = True
        vector_limit, value_limit = (14, 56) if vector_max else (8, 32)
        exp_group_limit, shared_predicates = 2, True
    plan = register_row_shape(lowerer, vector_limit=vector_limit, value_limit=value_limit)
    if plan is None:
        return None
    shape, vectors = plan
    statistics = {lowerer.materialized[n][0] for n in lowerer.kernel.nodes
                  if n.op in {'sum', 'min', 'max'}}
    if (set(lowerer.workspace_buffers) - statistics or lowerer.packed_views
            or lowerer.preparations):
        return None
    from .sve_reduction import _OUTPUT_STORES

    lowerer.workspace_buffers.clear()
    lowerer.workspace_bytes = lowerer.workspace_floats = 0
    body, row = [], lowerer.value('i64')
    prefix = lowerer.unravel(shape[:-1], row, body)
    chunks, predicates = [], {}
    for part in range(vectors):
        offset = part * lowerer.lanes
        if shared_predicates:
            active = min(lowerer.lanes, max(0, shape[-1] - offset))
            if active not in predicates:
                predicates[active] = (lowerer.emit(body, 'arm_full_predicate', 'vpred')
                    if active == lowerer.lanes else lowerer.emit(body, 'arm_predicate', 'vpred',
                                                               lowerer.const(body, active)))
            predicate = predicates[active]
        else:
            predicate = lowerer.emit(body, 'arm_predicate', 'vpred',
                                     lowerer.const(body, shape[-1] - offset))
        indices = prefix + (lowerer.const(body, min(offset, shape[-1] - 1)),)
        chunks.append((offset, indices, predicate, {}))
    saved = lowerer.region_values.copy()
    try:
        for node in lowerer.kernel.nodes:
            if node.op not in {'sum', 'min', 'max'}:
                continue
            if vector_max and node.op == 'max':
                full = lowerer.emit(body, 'arm_full_predicate', 'vpred')
                identity = lowerer.emit(body, 'arm_splat', 'vf32',
                                       lowerer.const(body, reduction_identity(node), 'f32'))
                result = identity
                for offset, indices, predicate, cache in chunks:
                    if offset >= shape[-1]:
                        continue
                    value = lowerer.vector_expression(node.args[0], indices, len(shape)-1,
                                                     predicate, body, cache)
                    if offset + lowerer.lanes > shape[-1]:
                        value = lowerer.emit(body, 'arm_select', 'vf32', full, predicate, value, identity)
                    result = lowerer.emit(body, 'arm_maximum', 'vf32', full, result, value)
                lowerer.region_values[node] = lowerer.emit(body, 'arm_horizontal_max', 'f32', full, result)
                continue
            prime_grouped_exp(lowerer, node.args[0], chunks, shape[-1], body, group_limit=exp_group_limit)
            result = lowerer.const(body, reduction_identity(node), 'f32')
            for _, indices, predicate, cache in chunks:
                value = lowerer.vector_expression(node.args[0], indices, len(shape)-1,
                                                 predicate, body, cache)
                if node.op == 'sum':
                    result = lowerer.emit(body, 'arm_horizontal_sum', 'f32', predicate, result, value)
                else:
                    part = lowerer.emit(body, 'arm_horizontal_' + node.op, 'f32', predicate, value)
                    result = lowerer.emit(body, 'maximum' if node.op == 'max' else 'minimum',
                                          'f32', result, part)
            lowerer.region_values[node] = result
        for output_id, node in enumerate(lowerer.kernel.outputs):
            if node.shape == shape:
                for offset, indices, predicate, cache in chunks:
                    if offset >= shape[-1]:
                        continue
                    value = lowerer.vector_expression(node, indices, len(shape)-1, predicate, body, cache)
                    position = lowerer.binary(body, 'add', lowerer.binary(body, 'mul', row,
                                               lowerer.const(body, shape[-1])), lowerer.const(body, offset))
                    body.append(Instruction(_OUTPUT_STORES[node.dtype.value], args=(predicate, position, value),
                                            attrs={'output': output_id}))
            else:
                predicate = lowerer.emit(body, 'arm_predicate', 'vpred', lowerer.const(body, 1))
                indices = prefix + ((lowerer.const(body, 0),) if node.shape == shape[:-1] + (1,) else ())
                value = lowerer.vector_expression(node, indices, -1, predicate, body, {})
                body.append(Instruction(_OUTPUT_STORES[node.dtype.value], args=(predicate, row, value),
                                        attrs={'output': output_id}))
    finally:
        lowerer.region_values = saved
    return lowerer.make_program([Instruction('for', attrs={'iv': row, 'extent': math.prod(shape[:-1]),
                                                          'row_register_vectors': vectors}, body=body)],
                                lowerer.packing())
