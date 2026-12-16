"""Stage independent vector math before an unchanged reduction update chain."""
from .lowering import Instruction, reduction_identity


def plan(lowerer, nodes):
    source, axis = nodes[0].args[0], nodes[0].attr('axis')
    if (axis != len(source.shape)-1 or source.shape[axis] < 4*lowerer.lanes
            or lowerer.schedule.tile[1] != lowerer.lanes
            or lowerer.schedule.math_mode != 'strict'
            or any(n.dtype.value != 'f32' or n.op == 'sum'
                   and dict(n.attrs).get('order') != 'reassociated' for n in nodes)):
        return None
    filling = getattr(lowerer, 'filling_materialized', ())
    anchors = [lowerer.group_anchor(n.args[0], unmaterialized=filling) for n in nodes]
    anchor = anchors[0]
    return anchor if anchor is not None and anchor.dtype.value == 'f32' and all(
        value is anchor for value in anchors) else None


def lower(lowerer, nodes, indices, outer):
    anchor = plan(lowerer, nodes)
    if anchor is None:
        return None
    l = lowerer
    from .approximate_exp import group_for_node
    from .consumer_materialization import fill_vector
    axis, length = nodes[0].attr('axis'), nodes[0].args[0].shape[-1]
    trees = tuple(n.op == 'sum' for n in nodes)
    types = tuple('vf32' if tree else 'f32' for tree in trees)
    accs = tuple(l.value(t) for t in types)
    results = tuple(l.value(t) for t in types)
    initials = tuple(l.emit(outer, 'arm_splat', 'vf32', l.const(outer, 0, 'f32'))
                     if tree else reduction_identity(n) for n,tree in zip(nodes,trees))
    full = l.emit(outer, 'arm_full_predicate', 'vpred')
    inner, chunk = [], l.value('i64')
    start = l.binary(inner, 'mul', chunk, l.const(inner, 4*l.lanes))
    coordinates, caches, arguments = [], [], []
    for vector in range(4):
        col = l.binary(inner, 'add', start, l.const(inner, vector*l.lanes))
        point = (*indices, col)
        cache = {}
        arguments.append(l.vector_expression(anchor.args[0], point, axis, full, inner, cache))
        coordinates.append(point)
        caches.append(cache)
    values = group_for_node(anchor, l, full, arguments, inner)

    def update(body, pg, accumulators, terms, tail=False):
        updates = []
        for node,tree,acc,value in zip(nodes,trees,accumulators,terms):
            if tree:
                added = l.emit(body, 'arm_add', 'vf32', pg, acc, value)
                updates.append(l.emit(body, 'arm_select', 'vf32', pg, pg, added, acc) if tail else added)
            else:
                part = l.emit(body, 'arm_horizontal_'+node.op, 'f32', pg, value)
                updates.append(l.emit(body, 'maximum' if node.op == 'max' else 'minimum', 'f32', acc, part))
        return tuple(updates)

    updates = accs
    for point,cache,value in zip(coordinates,caches,values):
        cache[l.group_key(anchor,point,axis)] = value
        if anchor in getattr(l, 'filling_materialized', ()):
            fill_vector(l,anchor,point,axis,full,inner,cache)
        terms = tuple(l.vector_expression(n.args[0],point,axis,full,inner,cache) for n in nodes)
        updates = update(inner,full,updates,terms)
    outer.append(Instruction('reduce_group', args=updates, attrs={
        'iv':chunk,'extent':length//(4*l.lanes),'accs':accs,'results':results,
        'initials':initials,'staged_reduction_math':True}, body=inner))
    for col in range(length//(4*l.lanes)*(4*l.lanes),length,l.lanes):
        pg = l.emit(outer,'arm_predicate','vpred',l.const(outer,length-col))
        point = (*indices,l.const(outer,col))
        cache = {}
        terms = tuple(l.vector_expression(n.args[0],point,axis,pg,outer,cache) for n in nodes)
        results = update(outer,pg,results,terms,tail=True)
    return tuple(l.emit(outer,'arm_horizontal_tree_sum','f32',full,value) if tree else value
                 for tree,value in zip(trees,results))
