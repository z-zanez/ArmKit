"""Cache-local full-vector interleaving into existing INT8 operand words."""
from dataclasses import replace
from .lowering import Instruction


def select_schedule(kernel, schedule, target):
    from .cache_locality import private_l2_bytes
    products = [n for n in kernel.nodes if n.op == 'matmul' and n.args[0].dtype.value == 'i8']
    if not products:
        return schedule
    cache = private_l2_bytes(target)
    if cache is None:
        return schedule
    lanes = target.sme_bits // 32
    # A narrow panel touches one source cache line per K row, plus its packed
    # output. Keep small panels on the existing low-overhead preparation path.
    line_bytes = 64
    for dot in products:
        k = dot.args[0].shape[-1]
        if type(k) is int and k * (line_bytes + lanes) > cache // 3:
            return replace(schedule, _int8_vector_pack=True)
    return schedule


def region(l, operand, axis, base, start, stop, first, last):
    width = 4 * l.lanes
    if (l.half or l.grouped or l.target.sve_bits != l.target.sme_bits
            or start % width or stop - start < width or first == last):
        return None
    from .int8_pack_regions import _region
    end = start + (stop - start) // width * width
    result = _interleave(l, operand, axis, base, start, end, first, last)
    result += _region(l, operand, axis, base, end, stop, first, last, 'vector')
    return result


def _interleave(l, operand, axis, base, start, stop, first, last):
    leaf, _ = l.view(operand)
    panel_iv, group = l.value('i64'), l.value('i64')
    body = []
    outer = l.binary(body, 'add', l.const(body, start),
                     l.binary(body, 'mul', panel_iv, l.const(body, 4*l.lanes)))
    current_group = l.binary(body, 'add', group, l.const(body, first))
    reduction = l.binary(body, 'mul', current_group, l.const(body, 4))
    pg = l.emit(body, 'arm_full_predicate', 'vpred')
    rows = []
    for term in range(4):
        current = l.binary(body, 'add', reduction, l.const(body, term))
        indices = (outer, current) if axis == 0 else (current, outer)
        source = l.view_offset(operand, indices, body)
        rows.append(l.emit(body, 'arm_source_words', 'vi32', pg, source,
                           input=l.inputs[leaf], alignment=1))
    for pair in range(2):
        left = l.emit(body, 'arm_zip_bytes', 'vi32', rows[0], rows[1], half=pair)
        right = l.emit(body, 'arm_zip_bytes', 'vi32', rows[2], rows[3], half=pair)
        for half in range(2):
            value = l.emit(body, 'arm_zip_halfs', 'vi32', left, right, half=half)
            panel = l.binary(body, 'add', l.binary(body, 'idiv', outer, l.const(body, l.lanes)),
                             l.const(body, 2*pair+half))
            offset = l.offset(body, panel, current_group, l.const(body, 0), l.const(body, 0), base)
            words = l.binary(body, 'idiv', offset, l.const(body, 4))
            body.append(Instruction('arm_workspace_store_i32', args=(pg, words, value)))
    if not l.panel_width:
        from .packing_tiles import rectangular_tiles
        from .sme_panel import clone_region
        result = []
        def tile(block, starts, sizes):
            pi, gi = l.value('i64'), l.value('i64')
            inner = [Instruction('add', panel_iv, (starts[0], pi)), *body]
            middle = [Instruction('add', group, (starts[1], gi)),
                      Instruction('for', attrs={'iv': pi, 'extent': sizes[0]}, body=inner)]
            block.extend(clone_region(l, [Instruction('for',
                attrs={'iv': gi, 'extent': sizes[1]}, body=middle)]))
        rectangular_tiles(l, ((stop-start)//(4*l.lanes), last-first),
                          (2, l.lanes), (0, 1), result, tile)
        return result
    groups = [Instruction('for', attrs={'iv': group, 'extent': last-first}, body=body)]
    return l.pack_outer_loop(axis, panel_iv, start, stop, 4*l.lanes, groups)
