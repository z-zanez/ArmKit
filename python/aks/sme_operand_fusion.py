"""Evaluate pure operand expressions directly into SME packing layouts."""
from dataclasses import replace
from .preparation_work import preparation_block
from .ir import Kernel
from .lowering import Instruction
from .partition import _input_view


def widened_input(node):
    return (node.op == 'cast' and node.dtype.value == 'f32'
            and node.args[0].dtype.value == 'bf16' and _input_view(node.args[0]))


def folded_input(node):
    """A matrix whose columns enumerate the trailing axes of one input row."""
    if node.op != 'reshape' or len(node.shape) != 2:
        return False
    raw = node.args[0]
    return (raw.op == 'input' and len(raw.shape) > 2 and raw.shape[0] == node.shape[0]
            and all(type(d) is int and d > 0 for d in raw.shape)
            and sum(d != 1 for d in raw.shape[1:]) > 1)


def permuted_rows(node):
    """A preserved unit of rows followed by a collapsed permutation."""
    if node.op != 'reshape' or node.dtype.value != 'f32' or len(node.shape) != 2:
        return False
    view = node.args[0]
    return (view.op == 'transpose' and view.args[0].op == 'input'
            and len(view.shape) > 2 and view.attr('axes')[0] == len(view.shape) - 1
            and node.shape[0] == view.shape[0] and node.shape[1] > 1
            and all(type(d) is int and d > 0 for d in view.shape))


def shifted_rows(node):
    """Screen candidate views. The packer proves each axis mapping before lowering."""
    if node.op != 'reshape' or len(node.shape) != 2 or node.dtype.value != 'f32':
        return False
    source = node.args[0]
    if len(source.shape) < 3 or source.shape[0] <= 1 or node.shape[1] <= 1:
        return False
    fields = source.shape[0]
    while source.op in ('transpose', 'reshape'):
        source = source.args[0]
    if source.op != 'window' or source.attr('stride') != 1:
        return False
    while source.op in ('window', 'transpose', 'reshape'):
        source = source.args[0]
    return source.op == 'input' and bool(source.shape) and source.shape[-1] == fields


def computed_operand(node):
    if node.dtype.value != 'f32':
        return False
    # These exact conversions can write the packed operand directly.
    widened = (len(node.shape) == 2 and node.op == 'cast'
               and node.args[0].dtype.value in {'bf16', 'f16', 'i8', 'u8'}
               and (_input_view(node.args[0]) or folded_input(node.args[0])))
    return (widened or folded_input(node) or permuted_rows(node) or shifted_rows(node)
            or _pure_operand(node, {'f32', 'bool'}))


def widen_bfloat_product(kernel, *, row_chain=False):
    """Preserve BF16 storage and ordered FP32 FMA, avoiding BFDotAdd rounding."""
    products = [node for node in kernel.nodes if node.op in ('matmul', 'batched_matmul')]
    if not row_chain and (len(products) != 1 or products[0].op != 'matmul'
            or not all(_input_view(arg) for arg in products[0].args)):
        return kernel
    widen = {node for node in products if node.args[0].dtype.value == 'bf16'}
    if not widen:
        return kernel
    rewritten = {}
    for node in kernel.nodes:
        args = tuple(rewritten[arg] for arg in node.args)
        if node in widen:
            args = tuple(replace(arg.cast('f32'), source=arg.source) for arg in args)
        rewritten[node] = replace(node, args=args) if args != node.args else node
    return Kernel(kernel.name, tuple(rewritten[node] for node in kernel.outputs),
                  locations=kernel.locations)


def computed_half_operand(node, *, max_rank=2):
    return node.dtype.value in {'f16', 'bf16'} and _pure_operand(
        node, {'f16', 'bf16', 'f32', 'bool'}, casts=True, max_rank=max_rank)


def computed_int8_operand(node, *, max_rank=2):
    return node.dtype.value == 'i8' and _pure_operand(node, {'i8', 'u8', 'i32', 'f32', 'bool'},
                                                    casts=True, integers=True, max_rank=max_rank)


def shared_operands(kernel, consumers=None, ancestors=None):
    """Find private producer regions used exclusively as repeated dot operands."""
    if consumers is None or ancestors is None:
        consumers, ancestors = {node:set() for node in kernel.nodes}, {}
        for node in kernel.nodes:
            for arg in node.args:
                consumers[arg].add(node)
            ancestors[node] = {node}.union(*(ancestors[arg] for arg in node.args))
    roots = set(kernel.outputs)
    result = set()
    for node in kernel.nodes:
        users = consumers[node]
        if len(users) < 2 or not (computed_operand(node) or computed_half_operand(node)
                                 or computed_int8_operand(node)):
            continue
        if any(user.op not in ('matmul', 'block_scaled_matmul')
               or node not in user.args[:2] for user in users):
            continue
        region = ancestors[node]
        if all(value not in roots and consumers[value] <= region | users
               for value in region if value.op not in {'input', 'constant', 'transpose', 'index'}):
            result.add(node)
    return result


def _pure_operand(node, types, *, casts=False, integers=False, max_rank=2):
    if _input_view(node) or not 2 <= len(node.shape) <= max_rank:
        return False
    allowed = {'constant', 'add', 'sub', 'mul', 'div', 'fma', 'sqrt', 'abs', 'exp', 'log', 'tanh', 'sin', 'cos',
               'floor', 'ceil', 'trunc', 'round_even', 'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select', 'broadcast_to',
               'logical_and', 'logical_or', 'logical_xor', 'logical_not'}
    if types == {'f32', 'bool'}:
        allowed.add('pow')
    if casts:
        allowed.add('cast')
    if integers:
        from .integer import INTEGER_OPS
        allowed.update(INTEGER_OPS)
    for value in Kernel('operand', node).nodes:
        if value.dtype.value not in types or len(value.shape) > max_rank:
            return False
        if _input_view(value):
            if not value.dtype.floating and not integers:
                return False
        elif value.op not in allowed:
            return False
    return True


class OperandExpression:
    def __init__(self, lowerer):
        from .sve_reduction import SVEReductionLowerer
        self.lowerer = lowerer
        self.lanes = lowerer.packing_lanes
        self.region_values, self.row_cache_values, self.materialized = {}, {}, {}
        self.group_key = SVEReductionLowerer.group_key

    def __getattr__(self, name):
        return getattr(self.lowerer, name)

    def emit(self, *args, **kwargs):
        from .lowering import Lowerer
        return Lowerer.emit(self.lowerer, *args, **kwargs)

    def vector_expression(self, *args):
        from .sve_reduction import SVEReductionLowerer
        return SVEReductionLowerer.vector_expression(self, *args)

    def scalar_lanes(self, *args):
        from .sve_reduction import SVEReductionLowerer
        return SVEReductionLowerer.scalar_lanes(self, *args)

    def linear_offset(self, *args):
        from .sve_reduction import SVEReductionLowerer
        return SVEReductionLowerer.linear_offset(self, *args)

    def load_view(self, node, indices, axis, predicate, body):
        leaf, _ = self.view(node)
        offset = self.view_offset(node, indices, body)
        scalar_type, vector_type, splat = ('f32', 'vf32', 'arm_splat') if node.dtype.floating else (
            'i32', 'vi32', 'arm_splat_i32')
        if axis < 0 or node.shape[axis] == 1:
            scalar = self.emit(body, 'load', node.dtype.value, offset, input=self.inputs[leaf])
            scalar = self.cast(body, scalar, scalar_type)
            value = self.emit(body, splat, vector_type, scalar)
            return self.emit(body, 'arm_to_predicate', 'vpred', predicate, value) if node.dtype.value == 'bool' else value
        stride = self.view_stride(node, axis, body)
        lanes = self.emit(body, 'arm_index_i32', 'vi32', self.const(body, 0, 'i32'),
                          self.const(body, 1, 'i32'))
        if node.dtype.value == 'bool':
            zero = self.emit(body, 'arm_predicate', 'vpred', self.const(body, 0))
            vector_type = 'vpred'
        else:
            zero = self.emit(body, splat, vector_type, self.const(body, 0, scalar_type))
        return self.emit(body, 'arm_gather', vector_type, predicate, lanes, zero, stride, offset,
                         input=self.inputs[leaf], storage=node.dtype.value, index_extent=self.lanes, affine_view=True)


def _pack_permuted_rows(d, node, base, order, panel):
    """Read the original fast axis once per K position into the SME panel."""
    src = node.args[0]
    outer, inner = [], []
    tile = d.value('i64')
    row = d.binary(outer, 'mul', tile, d.const(outer, panel))
    count = d.binary(outer, 'sub', d.const(outer, node.shape[0]), row)
    pg = d.emit(outer, 'arm_predicate', 'vpred', count)
    axes = tuple((d.value('i64'), extent) for extent in src.shape[1:])
    coords = (row, *(iv for iv, _ in axes))
    k = d.const(inner, 0)
    for iv, extent in axes:
        k = d.binary(inner, 'add', d.binary(inner, 'mul', k, d.const(inner, extent)), iv)
    vec = OperandExpression(d).load_view(src, coords, 0, pg, inner)
    dst = d.packed_offset(node, (row, k), inner, base, order, panel)
    inner.append(Instruction('arm_workspace_store', args=(pg, dst, vec)))
    for iv, extent in reversed(axes):
        inner = [Instruction('for', attrs={'iv': iv, 'extent': extent}, body=inner)]
    outer.extend(inner)
    tiles = (node.shape[0] + panel - 1) // panel
    return [Instruction('for', attrs={'iv': tile, 'extent': tiles}, body=outer)]


@preparation_block
def pack_expression(lowerer, node, axis, base, order, panel):
    if shifted_rows(node):
        from .window_input import pack_shifted_rows
        return pack_shifted_rows(lowerer, node, axis, base, order, panel)
    if permuted_rows(node):
        if axis != 0 or not panel or lowerer.packing_lanes != panel:
            raise NotImplementedError('permuted row packing requires a full left vector panel')
        return _pack_permuted_rows(lowerer, node, base, order, panel)
    legacy = _pack_expression_linear(lowerer, node, axis, base, order, panel)
    # A contiguous reduction axis allows one vector load per source row.
    # Transpose while widening, retaining the original packed-panel ABI.
    if (lowerer.schedule.matrix_engine == 'sme' and axis in (0, 1)
            and node.op == 'cast' and node.args[0].dtype.value in {'bf16', 'f16'}
            and _input_view(node.args[0]) and min(node.shape) >= lowerer.lanes
            and panel % lowerer.lanes == 0):
        from .sme_za_pack import fp32_view
        return fp32_view(lowerer, node, axis, base, order, panel, legacy)
    if (axis == 0 and folded_input(node) and node.dtype.value == 'f32'
            and min(node.shape) >= lowerer.lanes):
        from .sme_za_pack import fp32_view
        return fp32_view(lowerer, node, axis, base, order, panel, legacy)
    width, views = packing_block(node, axis, panel, lowerer.packing_lanes)
    if not width:
        return legacy
    body, eligible = [], None
    for view in views:
        contiguous = lowerer.direct_view(view, 1-axis, body)
        outer = lowerer.direct_view(view, axis, body)
        strided = lowerer.binary(body, 'eq', outer, lowerer.const(body, False, 'bool'), 'bool')
        value = lowerer.binary(body, 'and', contiguous, strided, 'bool')
        eligible = value if eligible is None else lowerer.binary(body, 'and', eligible, value, 'bool')
    body.append(Instruction('if', args=(eligible,), attrs={'packing_traversal':'blocked'},
        body=_pack_expression_blocked(lowerer, node, axis, base, order, panel, width)))
    fallback = lowerer.binary(body, 'eq', eligible, lowerer.const(body, False, 'bool'), 'bool')
    body.append(Instruction('if', args=(fallback,), body=legacy))
    return body


def packing_block(node, axis, panel, lanes):
    """Bound source-row reuse without changing the packed destination ABI."""
    width = 4*lanes
    span = panel or node.shape[axis]
    # Short source runs favor the original traversal; block only long rows.
    if span < 2*width or node.shape[1-axis]*4 < max(4096, 8*width):
        return 0, ()
    from .access_analysis import input_views
    views = input_views(node, full_shape=True)
    return (width, views) if views else (0, ())


def _pack_expression_blocked(l, node, axis, base, order, panel, width):
    evaluator = OperandExpression(l)
    span = panel or node.shape[axis]
    panels, tiles, reduction, vectors, active = [], [], [], [], []
    pi, ti, ri, vi = (l.value('i64') for _ in range(4))
    panel_start = l.binary(panels, 'mul', pi, l.const(panels, span))
    block_start = l.binary(tiles, 'mul', ti, l.const(tiles, width))
    first = l.binary(tiles, 'add', panel_start, block_start)
    block_width = l.minimum(tiles, l.const(tiles, width),
                            l.binary(tiles, 'sub', l.const(tiles, span), block_start))
    step = l.binary(vectors, 'mul', vi, l.const(vectors, evaluator.lanes))
    coordinate = l.binary(vectors, 'add', first, step)
    valid = l.binary(vectors, 'and',
        l.binary(vectors, 'lt', coordinate, l.const(vectors, node.shape[axis]), 'bool'),
        l.binary(vectors, 'lt', step, block_width, 'bool'), 'bool')
    count = l.minimum(active, l.binary(active, 'sub', block_width, step),
                      l.binary(active, 'sub', l.const(active, node.shape[axis]), coordinate))
    pg = evaluator.emit(active, 'arm_predicate', 'vpred', count)
    indices = (coordinate, ri) if axis == 0 else (ri, coordinate)
    value = evaluator.vector_expression(node, indices, axis, pg, active, {})
    offset = l.packed_offset(node, indices, active, base, order, panel)
    words = evaluator.emit(active, 'arm_reinterpret_i32', 'vi32', value)
    active.append(Instruction('arm_workspace_store_i32', args=(pg, offset, words)))
    vectors.append(Instruction('if', args=(valid,), body=active))
    reduction.append(Instruction('for', attrs={'iv':vi, 'extent':width//evaluator.lanes}, body=vectors))
    tiles.append(Instruction('for', attrs={'iv':ri, 'extent':node.shape[1-axis]}, body=reduction))
    panels.append(Instruction('for', attrs={'iv':ti, 'extent':(span+width-1)//width}, body=tiles))
    return [Instruction('for', attrs={'iv':pi, 'extent':(node.shape[axis]+span-1)//span}, body=panels)]


def _pack_expression_linear(lowerer, node, axis, base, order, panel):
    evaluator = OperandExpression(lowerer)
    span = panel or node.shape[axis]
    if not span or not node.shape[1-axis]:
        return []
    outer, reduction, vectors, active = [], [], [], []
    pi, ri, vi = (lowerer.value('i64') for _ in range(3))
    first = lowerer.binary(outer, 'mul', pi, lowerer.const(outer, span))
    step = lowerer.binary(vectors, 'mul', vi, lowerer.const(vectors, evaluator.lanes))
    coordinate = lowerer.binary(vectors, 'add', first, step)
    valid = lowerer.binary(vectors, 'lt', coordinate, lowerer.const(vectors, node.shape[axis]), 'bool')
    count = lowerer.minimum(active,
        lowerer.binary(active, 'sub', lowerer.const(active, span), step),
        lowerer.binary(active, 'sub', lowerer.const(active, node.shape[axis]), coordinate))
    predicate = evaluator.emit(active, 'arm_predicate', 'vpred', count)
    indices = (coordinate, ri) if axis == 0 else (ri, coordinate)
    value = evaluator.vector_expression(node, indices, axis, predicate, active, {})
    offset = lowerer.packed_offset(node, indices, active, base, order, panel)
    words = evaluator.emit(active, 'arm_reinterpret_i32', 'vi32', value)
    active.append(Instruction('arm_workspace_store_i32', args=(predicate, offset, words)))
    vectors.append(Instruction('if', args=(valid,), body=active))
    reduction.append(Instruction('for', attrs={'iv':vi, 'extent':(span+evaluator.lanes-1)//evaluator.lanes}, body=vectors))
    outer.append(Instruction('for', attrs={'iv':ri, 'extent':node.shape[1-axis]}, body=reduction))
    return [Instruction('for', attrs={'iv':pi, 'extent':(node.shape[axis]+span-1)//span}, body=outer)]


def pack_half_expression(lowerer, node, axis, base):
    """Pack two separately rounded K terms into each existing SME word."""
    return pack_word_expression(lowerer, node, axis, base)


@preparation_block
def pack_word_expression(lowerer, node, axis, base, *, evaluator=None):
    """Fill the packed ABI, including padding at each block-scale boundary."""
    l = lowerer
    evaluator = OperandExpression(l) if evaluator is None else evaluator
    width = min(evaluator.lanes, l.lanes)
    extent = node.shape[axis]
    panels = (extent + l.lanes - 1) // l.lanes
    if not panels or not l.k:
        return []
    panel, group = (l.value('i64') for _ in range(2))

    def vector_body(group, terms, first_k=None):
        body, active = [], []
        chunk = l.value('i64')
        lane = l.binary(body, 'mul', chunk, l.const(body, width))
        outer = l.binary(body, 'add', l.binary(body, 'mul', panel, l.const(body, l.lanes)), lane)
        destination = l.offset(body, panel, group, lane, l.const(body, 0), base)
        destination = l.binary(body, 'idiv', destination, l.const(body, 4))
        store_count = l.minimum(body, l.const(body, width), l.binary(body, 'sub', l.const(body, l.lanes), lane))
        store_pg = evaluator.emit(body, 'arm_predicate', 'vpred', store_count)
        zero = evaluator.emit(body, 'arm_splat_i32', 'vi32', l.const(body, 0, 'i32'))
        valid = l.binary(body, 'lt', outer, l.const(body, extent), 'bool')
        count = l.minimum(active, store_count, l.binary(active, 'sub', l.const(active, extent), outer))
        pg = evaluator.emit(active, 'arm_predicate', 'vpred', count)
        words = []
        word_reader = getattr(evaluator, 'packed_word', None)
        direct = (word_reader(node, axis, outer, group, first_k, pg, terms, active)
                  if word_reader is not None else None)
        if direct is not None:
            words.append(direct)
        for term in range(terms if direct is None else 0):
            start = first_k if first_k is not None else l.binary(active, 'mul', group, l.const(active, l.group_width))
            reduction = l.binary(active, 'add', start, l.const(active, term))
            indices = (outer, reduction) if axis == 0 else (reduction, outer)
            value = evaluator.vector_expression(node, indices, axis, pg, active, {})
            if l.half:
                words.append(evaluator.emit(active, 'arm_half_bits', 'vi32', pg, value, storage=node.dtype.value))
            else:
                mask = evaluator.emit(active, 'arm_splat_i32', 'vi32', l.const(active, 255, 'i32'))
                words.append(evaluator.emit(active, 'arm_integer_bit_and', 'vi32', pg, value, mask))
        packed = words[0]
        for term in range(1, len(words)):
            shift = evaluator.emit(active, 'arm_splat_i32', 'vi32', l.const(active, term*l.element_bytes*8, 'i32'))
            high = evaluator.emit(active, 'arm_integer_shift_left', 'vi32', pg, words[term], shift)
            packed = evaluator.emit(active, 'arm_integer_bit_or', 'vi32', pg, packed, high)
        packed = evaluator.emit(active, 'arm_integer_select', 'vi32', store_pg, pg, packed, zero)
        active.append(Instruction('arm_workspace_store_i32', args=(store_pg, destination, packed)))
        body.append(Instruction('if', args=(valid,), body=active))
        invalid = l.binary(body, 'eq', valid, l.const(body, False, 'bool'), 'bool')
        body.append(Instruction('if', args=(invalid,), body=[
            Instruction('arm_workspace_store_i32', args=(store_pg, destination, zero))]))
        return [Instruction('for', attrs={'iv':chunk, 'extent':(l.lanes+width-1)//width}, body=body)]

    if not l.grouped:
        body = [Instruction('for', attrs={'iv':group, 'extent':l.k//l.group_width},
                            body=vector_body(group, l.group_width))]
        if l.k % l.group_width:
            last = l.const(body, l.k//l.group_width)
            body += vector_body(last, l.k % l.group_width)
    else:
        scale = l.value('i64')
        def scale_body(scale, length):
            setup = []
            scale_k = l.binary(setup, 'mul', scale, l.const(setup, l.scale_block[2]))
            scale_word = l.binary(setup, 'mul', scale, l.const(setup, l.groups_per_scale))
            complete = []
            local = l.value('i64')
            packed_group = l.binary(complete, 'add', scale_word, local)
            first_k = l.binary(complete, 'add', scale_k, l.binary(complete, 'mul', local, l.const(complete, 4)))
            complete += vector_body(packed_group, 4, first_k)
            setup.append(Instruction('for', attrs={'iv':local, 'extent':length//4}, body=complete))
            if length % 4:
                packed_group = l.binary(setup, 'add', scale_word, l.const(setup, length//4))
                first_k = l.binary(setup, 'add', scale_k, l.const(setup, length//4*4))
                setup += vector_body(packed_group, length % 4, first_k)
            # Old artifacts stored fully padded final panels. Recreate their zero fill.
            final_words = l.groups - (l.scale_groups - 1) * l.groups_per_scale
            for missing in range((length+3)//4, final_words):
                zeros = []
                word = l.binary(zeros, 'add', scale_word, l.const(zeros, missing))
                chunk = l.value('i64')
                fill = []
                lane = l.binary(fill, 'mul', chunk, l.const(fill, width))
                count = l.minimum(fill, l.const(fill, width), l.binary(fill, 'sub', l.const(fill, l.lanes), lane))
                pg = evaluator.emit(fill, 'arm_predicate', 'vpred', count)
                offset = l.binary(fill, 'idiv', l.offset(fill, panel, word, lane, l.const(fill, 0), base), l.const(fill, 4))
                zero = evaluator.emit(fill, 'arm_splat_i32', 'vi32', l.const(fill, 0, 'i32'))
                fill.append(Instruction('arm_workspace_store_i32', args=(pg, offset, zero)))
                zeros.append(Instruction('for', attrs={'iv':chunk,'extent':(l.lanes+width-1)//width},body=fill))
                setup += zeros
            return setup
        body = [Instruction('for', attrs={'iv':scale,'extent':l.k//l.scale_block[2]},
                            body=scale_body(scale,l.scale_block[2]))]
        if l.k % l.scale_block[2]:
            last = l.const(body,l.k//l.scale_block[2])
            body += scale_body(last,l.k % l.scale_block[2])
    return l.pack_outer_loop(axis, panel, 0, panels*l.lanes, l.lanes, body)
