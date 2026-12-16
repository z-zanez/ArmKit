"""Remove unused preparations after proving invariant layout branches at bind time."""

from dataclasses import replace
import operator

from .lowering import iter_values as _values
from .workspace import ADDRESS_OPERATIONS


_BINARY = dict(add=operator.add, sub=operator.sub, mul=operator.mul,
    eq=operator.eq, ne=operator.ne, lt=operator.lt, le=operator.le,
    gt=operator.gt, ge=operator.ge, **{'and': operator.and_, 'or': operator.or_})


def _fold(body, *, strides=None, guards=None):
    decisions = {}
    supplied = None if guards is None else dict(guards)

    def visit(block, known):
        result = []
        for ins in block:
            if ins.op == 'if' and len(ins.args) == 1:
                condition = ins.args[0]
                choice = (known.get(condition) if supplied is None else supplied.get(condition.name))
                if type(choice) is bool:
                    decisions[condition.name] = choice
                    if choice: result.extend(visit(ins.body, known.copy()))
                    continue
            nested = visit(ins.body, known.copy())
            result.append(replace(ins, body=nested))
            value = None
            if ins.result is None or ins.result.dtype not in ('i64', 'i32', 'bool'):
                continue
            if ins.op == 'constant' and '_workspace_base' not in ins.attrs:
                value = ins.attrs.get('value')
            elif ins.op == 'stride' and strides is not None:
                slot = ins.attrs.get('slot')
                if type(slot) is int and 0 <= slot < len(strides): value = strides[slot]
            elif all(arg in known for arg in ins.args):
                operands = [known[arg] for arg in ins.args]
                if ins.op in _BINARY and len(operands) == 2:
                    value = _BINARY[ins.op](*operands)
                elif ins.op == 'logical_not' and len(operands) == 1:
                    value = not operands[0]
                elif ins.op == 'select' and len(operands) == 3 and type(operands[0]) is bool:
                    value = operands[1] if operands[0] else operands[2]
            if ins.result.dtype == 'bool':
                if type(value) is bool: known[ins.result] = value
            elif type(value) is int:
                bits = int(ins.result.dtype[1:])
                if -(1 << (bits-1)) <= value < 1 << (bits-1): known[ins.result] = value
        return result

    folded = visit(body, {})
    if supplied is not None and decisions != supplied:
        raise ValueError('unused preparation guards do not match computation branches')
    return folded, tuple(sorted(decisions.items()))


def _address_uses(program, body):
    roots = {name: {base} for name, base, _, _ in program.workspace_references}
    used = set()

    def visit(block):
        for ins in block:
            visit(ins.body)
            operands = set().union(*(roots.get(v.name, set()) for v in ins.args))
            if ins.result is not None and ins.op in ADDRESS_OPERATIONS:
                roots[ins.result.name] = operands
                if ins.body or len(operands) > 1: used.update(operands)
            else:
                used.update(operands)
            used.update(set().union(*(roots.get(v.name, set()) for v in _values(ins.attrs))))
            if type(ins.attrs.get('workspace')) is int: used.add(ins.attrs['workspace'])
            if ins.op in ('workspace_begin', 'workspace_touch'):
                used.update(ins.attrs.get('buffers', ()))
                if 'buffer' in ins.attrs: used.add(ins.attrs['buffer'])
    visit(body)
    return used, roots


def preparation_is_noop(program, strides):
    """Prove an internal producer has no reachable effects for fixed metadata."""
    body, _ = _fold((*program.setup, *program.body), strides=tuple(strides))
    pure = set(_BINARY) | {'constant', 'stride', 'logical_not', 'select'}

    def harmless(block):
        for ins in block:
            if ins.op == 'if' and len(ins.args) == 1:
                if not harmless(ins.body): return False
            elif ins.op == 'for' and type(ins.attrs.get('extent')) is int:
                if ins.attrs['extent'] < 0: return False
                if ins.attrs['extent'] and not harmless(ins.body): return False
            elif (ins.op not in pure or ins.body or ins.result is None
                  or ins.result.dtype not in ('i64', 'i32', 'bool')):
                return False
        return True

    return harmless(body)


def unused_preparations(program, inputs, outputs):
    """Prove unneeded packing from metadata, never from mutable tensor contents."""
    if program.schedule.output_layout != 'strided' or len(outputs) != len(program.kernel.outputs):
        return (), ()
    def has_column_export(block):
        return any(i.op == 'arm_za_read_vertical_f32' or has_column_export(i.body) for i in block)
    if not has_column_export(program.body): return (), ()
    arrays = (*inputs, *outputs)
    if len(inputs) != len(program.kernel.inputs):
        raise ValueError('preparation demand input count differs')
    strides = tuple(step // a.itemsize for a in arrays for step in a.strides)
    body, guards = _fold(program.body, strides=strides)
    if not guards: return (), ()
    used, _ = _address_uses(program, body)
    indices = tuple(i for i, r in enumerate(program.preparations)
                    if r.size and r.buffer not in used and dict(r.layout).get('kind') == 'vector-view')
    return (indices, guards) if indices else ((), ())


def specialize_unused_preparations(program, indices, guards):
    """Apply proven guards, retaining all effects on reachable paths and live storage."""
    indices = tuple(indices)
    if (any(type(i) is not int or not 0 <= i < len(program.preparations) for i in indices)
            or indices != tuple(sorted(set(indices)))):
        raise ValueError('invalid unused preparation indices')
    if not indices: return program, tuple(range(len(program.preparations)))
    if (not isinstance(guards, tuple) or any(not isinstance(g, tuple) or len(g) != 2
            or not isinstance(g[0], str) or type(g[1]) is not bool for g in guards)
            or guards != tuple(sorted(dict(guards).items()))):
        raise ValueError('invalid unused preparation guards')
    body, _ = _fold(program.body, guards=guards)
    used, roots = _address_uses(program, body)
    removed = {program.preparations[i].buffer for i in indices}
    if removed & used:
        raise ValueError('unused preparation still has a reachable address use')
    for base, size, _ in program.allocations:
        if base not in removed and size and any(max(base, r.buffer) < min(base+size, r.buffer+r.size)
                for i, r in enumerate(program.preparations) if i in indices):
            raise ValueError('unused preparation overlaps retained storage')

    def strip(block):
        result = []
        for ins in block:
            address = roots.get(ins.result.name, set()) if ins.result is not None else set()
            if address & removed:
                if (address - removed or ins.body or ins.op not in ADDRESS_OPERATIONS | {'constant'}
                        or ins.result.dtype not in ('i64', 'i32')):
                    raise ValueError('unused preparation address escapes scalar indexing')
                continue
            if any(roots.get(v.name, set()) & removed for v in _values((ins.args, ins.attrs))):
                raise ValueError('unused preparation address escapes retained instructions')
            result.append(replace(ins, body=strip(ins.body)))
        return result

    setup, regions, ordinals, covered = [], [], [], set()
    for index, region in enumerate(program.preparations):
        covered.update(range(region.start, region.stop))
        if index in indices: continue
        start = len(setup)
        # Existing producers are independent. Do not fold their control flow.
        setup.extend(program.setup[region.start:region.stop])
        regions.append(replace(region, start=start, stop=len(setup)))
        ordinals.append(index)
    if covered != set(range(len(program.setup))):
        raise ValueError('unused specialization requires declared setup regions')
    body = strip(body)

    def names(block):
        defined, used = set(), set()
        for ins in block:
            if ins.result is not None: defined.add(ins.result.name)
            used.update(v.name for v in _values((ins.args, ins.attrs)))
            nested_defined, nested_used = names(ins.body)
            defined.update(nested_defined)
            used.update(nested_used)
        return defined, used

    before, _ = names((*program.setup, *program.body))
    after, uses = names((*setup, *body))
    discarded = before - after
    # Layout folding can remove one address constant for a still-live buffer.
    # Drop only definitions actually deleted here, never pre-existing bad refs.
    if any(name in discarded and name in uses for name, _, _, _ in program.workspace_references):
        raise ValueError('unused preparation removed a live workspace definition')
    return replace(program, setup=setup, body=body, preparations=tuple(regions),
        allocations=tuple(a for a in program.allocations if a[0] not in removed),
        workspace_references=tuple(r for r in program.workspace_references
                                   if r[1] not in removed and r[0] not in discarded),
        workspace_plan=None), tuple(ordinals)
