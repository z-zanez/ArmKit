"""Remove bound direct-view packing only from metadata-guarded graph stages."""

from dataclasses import replace

from .lowering import Instruction, Value
from .workspace import ADDRESS_OPERATIONS


def specialize_direct_preparations(program, indices):
    """Return a compact region list plus its original indices.

    The caller must prove these view guards using bound strides and preserve
    those bindings during replay. Unknown address uses are rejected, not erased.
    Public kernels and their ordinary rebind fallback are never specialized.
    """
    indices = tuple(indices)
    if (any(type(i) is not int or not 0 <= i < len(program.preparations) for i in indices)
            or indices != tuple(sorted(set(indices)))):
        raise ValueError('invalid direct preparation indices')
    if not indices:
        return program, tuple(range(len(program.preparations)))
    removed = set()
    for index in indices:
        region = program.preparations[index]
        layout = dict(region.layout)
        if (layout.get('kind') != 'vector-view' or layout.get('conditional') is not True
                or layout.get('axis', -1) < 0 or not region.size):
            raise ValueError('direct specialization requires conditional view packing')
        removed.add(region.buffer)
    for base, size, _ in program.allocations:
        if base not in removed and size and any(
                max(base, r.buffer) < min(base + size, r.buffer + r.size)
                for i, r in enumerate(program.preparations) if i in indices):
            raise ValueError('direct preparation overlaps retained storage')

    roots = {name: {base} for name, base, _, _ in program.workspace_references}
    names = set()

    def collect(block):
        for ins in block:
            if ins.result is not None:
                names.add(ins.result.name)
            if 'iv' in ins.attrs:
                names.add(ins.attrs['iv'].name)
            if ins.body:
                collect(ins.body)

    collect(program.setup)
    collect(program.body)

    def fresh(dtype):
        index = len(names)
        while 'direct_pack_' + str(index) in names:
            index += 1
        name = 'direct_pack_' + str(index)
        names.add(name)
        return Value(name, dtype)

    loads = {'arm_packed_load', 'arm_integer_load', 'arm_half_load'}

    def rewrite(block):
        result = []
        for ins in block:
            body = rewrite(ins.body) if ins.body else []
            used = [roots.get(arg.name, set()) & removed for arg in ins.args]
            if any(roots.get(value.name, set()) & removed for value in ins.attrs.values()
                   if isinstance(value, Value)):
                raise ValueError('direct preparation address escapes through an attribute')
            if ins.attrs.get('workspace') in removed:
                raise ValueError('direct preparation has an opaque workspace use')
            if ins.result is not None and ins.op in ADDRESS_OPERATIONS:
                roots[ins.result.name] = set().union(*(roots.get(arg.name, set()) for arg in ins.args))
            address = roots.get(ins.result.name, set()) if ins.result is not None else set()
            if address & removed:
                if (body or address - removed or ins.op not in ADDRESS_OPERATIONS | {'constant'}
                        or ins.result.dtype not in {'i64', 'i32'}):
                    raise ValueError('direct preparation address escapes scalar indexing')
                continue
            args = ins.args
            if any(used):
                arity = (4, 5) if ins.op == 'arm_packed_load' else (4,)
                if (ins.op not in loads or body or len(ins.args) not in arity or not used[1]
                        or any(used[i] for i in range(len(used)) if i != 1)
                        or roots.get(ins.args[1].name, set()) - removed):
                    raise ValueError('direct preparation has an unsupported address use')
                offset, direct = fresh('i64'), fresh('bool')
                result.extend((Instruction('constant', result=offset, attrs={'value': 0}),
                               Instruction('constant', result=direct, attrs={'value': True})))
                args = (ins.args[0], offset, ins.args[2], direct, *ins.args[4:])
            if type(ins) is Instruction:
                result.append(Instruction(ins.op, ins.result, args, ins.attrs, body,
                                          operand_preparation=ins.operand_preparation))
            else:
                result.append(replace(ins, args=args, body=body))
        return result

    setup, regions, ordinals = [], [], []
    covered = set()
    for index, region in enumerate(program.preparations):
        covered.update(range(region.start, region.stop))
        if index in indices:
            continue
        start = len(setup)
        setup.extend(rewrite(program.setup[region.start:region.stop]))
        regions.append(replace(region, start=start, stop=len(setup)))
        ordinals.append(index)
    if covered != set(range(len(program.setup))):
        raise ValueError('direct specialization requires declared setup regions')
    body = rewrite(program.body)
    return replace(program, setup=setup, body=body, preparations=tuple(regions),
        allocations=tuple(a for a in program.allocations if a[0] not in removed),
        workspace_references=tuple(r for r in program.workspace_references if r[1] not in removed),
        workspace_plan=None), tuple(ordinals)
