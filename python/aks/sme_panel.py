"""Full-K operand panels: ordinary-mode packing and streaming consumption."""

from dataclasses import replace

from .lowering import Instruction, Value


def clone_region(l, block):
    # Workspace relocation uses program-wide value names, including definitions
    # in separate functions. Cloned full/tail regions must not share those names.
    names = {}

    def collect(items):
        for ins in items:
            if ins.result is not None:
                names[ins.result] = l.value(ins.result.dtype)
            if ins.op in ('for', 'reduce', 'reduce_group'):
                iv = ins.attrs['iv']
                names[iv] = l.value(iv.dtype)
            if ins.op == 'reduce':
                acc = ins.attrs['acc']
                names[acc] = l.value(acc.dtype)
            if ins.op == 'if_values':
                for v in ins.attrs['results']:
                    names[v] = l.value(v.dtype)
            if ins.op == 'reduce_group':
                for v in (*ins.attrs['accs'], *ins.attrs['results']):
                    names[v] = l.value(v.dtype)
            collect(ins.body)

    def value(v):
        if isinstance(v, tuple): return tuple(value(x) for x in v)
        if isinstance(v, list): return [value(x) for x in v]
        return names.get(v, v) if isinstance(v, Value) else v

    def rewrite(items):
        return [replace(ins, result=value(ins.result), args=tuple(value(a) for a in ins.args),
                        attrs={k: value(v) for k, v in ins.attrs.items()}, body=rewrite(ins.body))
                for ins in items]

    collect(block)
    return rewrite(block)


def pack_outer_loop(lowerer, variable, start, stop, step, body):
    l, bounds = lowerer, []
    origin = l.panel_origin
    first = l.emit(bounds, 'select', 'i64',
        l.binary(bounds, 'gt', origin, l.const(bounds, start), 'bool'), origin, l.const(bounds, start))
    end = l.minimum(bounds, l.const(bounds, stop),
                    l.binary(bounds, 'add', origin, l.const(bounds, l.panel_width)))
    extent = l.binary(bounds, 'sub', end, first)
    extent = l.emit(bounds, 'select', 'i64',
                    l.binary(bounds, 'gt', extent, l.const(bounds, 0), 'bool'), extent, l.const(bounds, 0))
    extent = l.binary(bounds, 'idiv', extent, l.const(bounds, step))
    base = l.binary(bounds, 'idiv', l.binary(bounds, 'sub', first, l.const(bounds, start)), l.const(bounds, step))
    local = l.value('i64')
    bind = Instruction('add', result=variable, args=(base, local))
    bounds.append(Instruction('for', attrs={'iv': local, 'extent': extent}, body=[bind] + body))
    return bounds


def panel_output_loops(l, rows, columns, im, jn):
    bm, bn, _ = l.schedule.tile
    width = l.panel_width
    prologue = l.prologue
    l.prologue = []

    def consume(span):
        # Local panel coordinates keep masks and packed offsets independent of
        # the global origin. Output and epilogue indices retain that origin.
        m_count = (span + bm - 1) // bm if l.panel_axis == 0 else (l.m + bm - 1) // bm
        n_count = (span + bn - 1) // bn if l.panel_axis == 1 else (l.n + bn - 1) // bn
        if l.schedule.tile_order == 'column-major':
            loops = [Instruction('for', attrs={'iv': jn, 'extent': n_count}, body=[
                Instruction('for', attrs={'iv': im, 'extent': m_count}, body=rows + columns)])]
        else:
            loops = [Instruction('for', attrs={'iv': im, 'extent': m_count}, body=rows + [
                Instruction('for', attrs={'iv': jn, 'extent': n_count}, body=columns)])]
        compute = clone_region(l, [Instruction('constant', result=l.panel_extent, attrs={'value': span})] + prologue + loops)
        axis = l.panel_axis
        pack = l.pack(l.dot.args[axis], axis, l.b_base if axis else 0) if l.groups and not (
            axis == 1 and l.schedule.direct_rhs) else []
        return pack + [Instruction('arm_stream', args=(l.panel_origin,), body=compute)]

    complete, tail = divmod(l.m if l.panel_axis == 0 else l.n, width)
    result = []
    if complete:
        driver, panel = [], l.value('i64')
        factor = l.const(driver, width)
        driver.append(Instruction('mul', result=l.panel_origin, args=(panel, factor)))
        driver += consume(width)
        result.append(Instruction('for', attrs={'iv': panel, 'extent': complete}, body=driver))
    if tail:
        result.append(Instruction('constant', result=l.panel_origin, attrs={'value': complete * width}))
        result += consume(tail)
    return result
