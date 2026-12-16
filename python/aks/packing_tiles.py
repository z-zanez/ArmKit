"""Group existing register-sized preparation tiles into cache-local regions."""
from .lowering import Instruction


def slab_contiguous_words(lowerer, body):
    """Visit neighboring source columns together within cache-slab packing."""
    if not lowerer.schedule.cache_block or lowerer.panel_width:
        return body
    panel, = body
    group, = panel.body
    shape = panel.attrs['extent'], group.attrs['extent']
    if shape[0] < 2 or shape[1] < 32:
        return body
    from .cache_locality import private_l2_bytes
    cache = private_l2_bytes(lowerer.target)
    # Reserve the rest for neighboring streams, code and other active data.
    if cache is None or 2 * shape[1] * lowerer.lanes * 4 <= cache // 3:
        return body
    from .sme_panel import clone_region
    result = []

    def tile(block, starts, sizes):
        pi, gi = lowerer.value('i64'), lowerer.value('i64')
        inner = [Instruction('add', panel.attrs['iv'], (starts[0], pi)), *group.body]
        middle = [Instruction('add', group.attrs['iv'], (starts[1], gi)),
                  Instruction('for', attrs=dict(iv=pi, extent=sizes[0]), body=inner)]
        # Peeling both dimensions emits distinct regions with fresh SSA names.
        block.extend(clone_region(lowerer, [Instruction('for',
            attrs=dict(iv=gi, extent=sizes[1]), body=middle)]))

    rectangular_tiles(lowerer, shape, (4, 32), (0, 1), result, tile)
    return result


def rectangular_tiles(lowerer, shape, grain, order, destination, emit, origins=None):
    """Peel rectangular tails while retaining the chosen tile visitation order."""
    if origins is None:
        origins = tuple(lowerer.const(destination, 0) for _ in shape)

    def axis(body, level, starts, sizes):
        if level == len(order):
            emit(body, starts, sizes)
            return
        dim = order[level]
        full, tail = divmod(shape[dim], grain[dim])

        def descend(target, offset, size):
            first = lowerer.binary(target, 'add', origins[dim], offset)
            axis(target, level + 1, {**starts, dim: first}, {**sizes, dim: size})

        if full:
            nested, iv = [], lowerer.value('i64')
            offset = lowerer.binary(nested, 'mul', iv, lowerer.const(nested, grain[dim]))
            descend(nested, offset, grain[dim])
            body.append(Instruction('for', attrs=dict(iv=iv, extent=full), body=nested))
        if tail:
            descend(body, lowerer.const(body, full * grain[dim]), tail)

    axis(destination, 0, {}, {})


def static_tiles(lowerer, shape, grain, destination, emit):
    """Preserve lexicographic tile order with static full and edge extents."""
    def axis(body, dimension, starts, extents):
        if dimension == len(shape):
            emit(body, starts, extents)
            return
        count, tail = divmod(shape[dimension], grain)
        if count:
            nested, iv = [], lowerer.value('i64')
            first = lowerer.binary(nested, 'mul', iv, lowerer.const(nested, grain))
            axis(nested, dimension + 1, starts + (first,), extents + (grain,))
            body.append(Instruction('for', attrs={'iv': iv, 'extent': count}, body=nested))
        if tail:
            first = lowerer.const(body, count * grain)
            axis(body, dimension + 1, starts + (first,), extents + (tail,))
    axis(destination, 0, (), ())


def cache_tiles(lowerer, shape, traversal, destination, tile):
    def emit_level(body, dimension, origins, sizes, starts, extents, grain, leaf):
        if dimension == len(traversal):
            leaf(body, starts, extents)
            return
        axis = traversal[dimension]
        count, tail = divmod(sizes[axis], grain)

        def nested(target, first, width):
            emit_level(target, dimension + 1, origins, sizes,
                       {**starts, axis: first}, {**extents, axis: width}, grain, leaf)

        if count:
            values, iv = [], lowerer.value('i64')
            first = lowerer.binary(values, 'mul', iv, lowerer.const(values, grain))
            first = lowerer.binary(values, 'add', origins[axis], first)
            nested(values, first, grain)
            body.append(Instruction('for', attrs={'iv': iv, 'extent': count}, body=values))
        if tail:
            first = lowerer.binary(body, 'add', origins[axis], lowerer.const(body, count*grain))
            nested(body, first, tail)

    def micro_tiles(body, origins, sizes):
        def emit_tile(target, starts, extents):
            tile(target, starts, {axis: lowerer.const(target, size) for axis, size in extents.items()})
        emit_level(body, 0, origins, sizes, {}, {}, 4, emit_tile)

    origins = {axis: lowerer.const(destination, 0) for axis in traversal}
    emit_level(destination, 0, origins, dict(enumerate(shape)), {}, {}, 32, micro_tiles)
