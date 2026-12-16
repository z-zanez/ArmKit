"""Move repeated lane permutations out of a broadcast row reduction."""
from dataclasses import replace
from math import prod

from .lowering import Instruction, iter_values
from .sme_panel import clone_region


def _split_lanes(body, updates, accs, cols, pg):
    """Sink a matching pair of shuffles past a full-width lane-wise reduction."""
    if len(cols) != 2:
        return False
    defs = {op.result: op for op in body if op.result is not None}
    loads, remove = {}, {}

    def same_address(x, y):
        if x == y:
            return True
        a, b = defs.get(x), defs.get(y)
        return (a is not None and b is not None and a.op == b.op and x.dtype == y.dtype
                and a.op in ('constant', 'add', 'mul', 'stride', 'eq', 'cast', 'workspace_base')
                and a.attrs == b.attrs and len(a.args) == len(b.args)
                and all(same_address(i, j) for i, j in zip(a.args, b.args)))

    def matching(x, y):
        if (x, y) == tuple(accs) or x == y == pg:
            return True
        a, b = defs.get(x), defs.get(y)
        if a is None or b is None or a.op != b.op or x.dtype != y.dtype:
            return False
        if x == y and a.op in ('arm_broadcast_half', 'arm_splat', 'arm_splat_i32'):
            return True
        if a.op == 'arm_zip_i32':
            if (a.args != b.args or a.args[0] == a.args[1]
                    or (a.attrs.get('half'), b.attrs.get('half')) != (0, 1)):
                return False
            remove[x], remove[y] = a.args
            return True
        if a.attrs != b.attrs:
            return False
        if a.op == 'arm_packed_load':
            if (len(a.args) != 5 or len(b.args) != 5 or a.attrs.get('splat')
                    or a.args[0] != pg or b.args[0] != pg or (a.args[-1], b.args[-1]) != tuple(cols)
                    or not all(same_address(i, j) for i, j in zip(a.args[1:4], b.args[1:4]))):
                return False
            loads[x] = a
            loads[y] = b
            return True
        return (a.op in ('arm_add','arm_mul','arm_sub','arm_cast','arm_product_sub','arm_fma')
                and len(a.args) == len(b.args) and all(matching(i, j) for i, j in zip(a.args, b.args)))

    if not matching(*updates) or not remove or len(loads) != 2:
        return False
    return loads, remove


def stage_operand(d, outer, iv, indices, shape, length):
    width = d.lanes * 2
    # Amortize two shuffles and a pair of stores across the reused rows.
    # Keep the additional per-worker scratch within 32 KiB.
    if not shape or shape[-1] < 8 or length % width or not 0 < length * 4 <= 32768:
        return None
    loops = [i for i in outer if i.op == 'reduce_group']
    if len(loops) != 1:
        return None
    loop = loops[0]
    if (loop.attrs['extent'] * width != length or len(loop.args) != 2
            or len(loop.attrs['results']) != 2 or 'initials' in loop.attrs):
        return None
    body = loop.body
    if not any(i.op == 'arm_zip_i32' for i in body):
        return None
    loads = [i for i in body if i.op == 'arm_packed_load']
    if len(loads) != 2 or any(len(i.args) != 5 for i in loads):
        return None
    cols = [i.args[-1] for i in loads]
    pg = loads[0].args[0]
    match = _split_lanes(body, loop.args, loop.attrs['accs'], cols, pg)
    if not match:
        return None
    selected, remove = match
    if tuple(selected) != tuple(i.result for i in loads):
        return None
    defs = {i.result: i for i in outer + body if i.result is not None}
    # Check both vector addresses use the same contiguous chunk.
    k = loop.attrs['iv']
    for j, col in enumerate(cols):
        add = defs.get(col)
        if not add or add.op != 'add':
            return None
        mul, off = (defs.get(x) for x in add.args)
        if (not mul or mul.op != 'mul' or mul.args[0] != k or not off or off.op != 'constant'
                or off.attrs['value'] != j * d.lanes or mul.args[1] not in defs
                or defs[mul.args[1]].op != 'constant' or defs[mul.args[1]].attrs['value'] != width):
            return None
    needed = {i.result for i in loads}
    for ins in reversed(outer[:outer.index(loop)] + body):
        if ins.result is not None and ins.result in needed:
            if ins.op not in ('constant','arm_predicate','arm_full_predicate','add','mul','idiv',
                              'rem','arm_packed_load','stride','eq','cast'):
                return None
            needed.update(iter_values(ins.args))
    if indices[-1] in needed:
        return None
    # An outer index can only enter the copied address via floor(row / repeats).
    for ins in outer + body:
        if ins.result in needed and iv in ins.args:
            if (ins.op != 'idiv' or ins.args[0] != iv or ins.args[1] not in defs
                    or defs[ins.args[1]].op != 'constant' or defs[ins.args[1]].attrs['value'] != shape[-1]):
                return None
    if any(i.body for i in outer[outer.index(loop)+1:]):
        return None
    slot = d.reserve_workspace(4 * length)
    group, r = d.value('i64'), d.value('i64')
    block = [Instruction('workspace_begin', attrs={'buffer': slot})]
    base = d.binary(block, 'mul', group, d.const(block, shape[-1]))
    prep = [replace(i, args=tuple(base if x == iv else x for x in i.args))
            for i in outer[:outer.index(loop)] + body if i.result is not None and i.result in needed]
    words = [d.emit(prep, 'arm_reinterpret_i32', 'vi32', i.result) for i in loads]
    for j in range(2):
        bits = d.emit(prep, 'arm_unzip_i32', 'vi32', *words, half=j)
        value = d.emit(prep, 'arm_reinterpret_f32', 'vf32', bits)
        offset = d.binary(prep,'add',d.workspace_base(prep,slot,unit=4),cols[j])
        prep.append(Instruction('arm_workspace_store', args=(pg, offset, value)))
    block += clone_region(d, [Instruction('for', attrs={'iv':k,'extent':length // width}, body=prep)])
    new = []
    for ins in body:
        if ins.result in selected:
            off = d.binary(new,'add',d.workspace_base(new,slot,unit=4),ins.args[-1])
            new.append(Instruction('arm_workspace_load',ins.result,(pg,off),{'splat':False}))
        elif ins.result not in remove:
            new.append(replace(ins, args=tuple(remove.get(a,a) for a in ins.args)))
    loop.body = new
    results = loop.attrs['results']
    after = []
    words = [d.emit(after,'arm_reinterpret_i32','vi32',v) for v in results]
    restore = {v:d.emit(after,'arm_reinterpret_f32','vf32',
                        d.emit(after,'arm_zip_i32','vi32',*words,half=j)) for j,v in enumerate(results)}
    pos = outer.index(loop)+1
    row = [Instruction('add',iv,(base,r))]+outer[:pos]+after+[
        replace(i,args=tuple(restore.get(a,a) for a in i.args)) for i in outer[pos:]]
    block.append(Instruction('for',attrs={'iv':r,'extent':shape[-1]},body=row))
    return [Instruction('for',attrs={'iv':group,'extent':prod(shape[:-1])},body=block)]
