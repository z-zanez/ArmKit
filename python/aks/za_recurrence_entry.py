"""Separate once-only preparation from an ordered, nonempty ZA recurrence."""
from dataclasses import replace

from .column_export import remap
from .lowering import Instruction, Value
from .vector_phases import definitions, walk


def peel(loop, occupied):
    """Caller proves a nonempty canonical loop inside one owned ZA lifetime.

    Duplicate only the recurrence, not its invariant product/preparation. The
    first iteration keeps its original instruction order and floating mode.
    """
    if (loop.op != 'for' or loop.attrs.get('start', 0) != 0
            or loop.attrs.get('step', 1) != 1
            or not isinstance(loop.attrs.get('extent'), Value)):
        return None
    iv = loop.attrs['iv']
    original = tuple(walk(loop.body))
    if not any(i.attrs.get('invariant_product') for i in original):
        return None

    def simplify(block, known, first):
        known, result = dict(known), []
        for ins in block:
            value = None
            if ins.op == 'constant' and ins.result.dtype in {'i64', 'i32', 'bool'}:
                value = ins.attrs['value']
            elif ins.op == 'eq' and iv in ins.args:
                other = ins.args[1] if ins.args[0] == iv else ins.args[0]
                if known.get(other) == 0:
                    value = first
            elif ins.op == 'cast' and ins.result.dtype == 'i64' and ins.args[0] in known:
                value = int(known[ins.args[0]])
            elif ins.op in {'eq', 'ne'} and all(v in known for v in ins.args):
                equal = known[ins.args[0]] == known[ins.args[1]]
                value = equal if ins.op == 'eq' else not equal
            if value is not None:
                known[ins.result] = value
                ins = Instruction('constant', ins.result, attrs={'value': value})
            if ins.op == 'if' and ins.args[0] in known:
                if known[ins.args[0]]:
                    result.extend(simplify(ins.body, known, first))
                continue
            if ins.body:
                attrs = dict(ins.attrs)
                if ins.op == 'if_values':
                    split = attrs['then_count']
                    yes = simplify(ins.body[:split], known, first)
                    body = yes + simplify(ins.body[split:], known, first)
                    attrs['then_count'] = len(yes)
                else:
                    body = simplify(ins.body, known, first)
                ins = replace(ins, attrs=attrs, body=body)
            result.append(ins)
        return result

    first = replace(loop, attrs={**loop.attrs, 'extent': 1, 'resident_entry': True},
                    body=simplify(loop.body, {}, True))
    tail = replace(loop, attrs={**loop.attrs, 'resident_tail': True},
                   body=simplify(loop.body, {}, False))
    remaining = tuple(walk(tail.body))
    # Unknown first predicates, folded integer work or reference side effects
    # do not establish a reusable, once-only product boundary.
    if (any(i.attrs.get('invariant_product') or i.attrs.get('invariant_packing')
            for i in remaining)
            or any(i.op.startswith(('reference_', 'atomic_')) or i.op == 'check'
                   for i in original)):
        return None
    # Bound code growth structurally: a small recurrence may be duplicated,
    # but a second large body is not justified by removing first-trip tests.
    if len(remaining) * 2 > len(original):
        return None
    def fresh(value):
        name = 'za_entry_' + value.name
        while name in occupied:
            name = '_' + name
        occupied.add(name)
        return replace(value, name=name)

    mapping = {}
    for ins in walk([first]):
        for value in definitions(ins):
            if value in mapping:
                continue
            mapping[value] = fresh(value)

    def rename(ins, mapping):
        return replace(ins, result=remap(ins.result, mapping), args=remap(ins.args, mapping),
                       attrs=remap(ins.attrs, mapping), body=[rename(i, mapping) for i in ins.body])
    # The common lowered for-loop ABI is zero-based. Express the remaining
    # count and original ordinal explicitly rather than invent a start attr.
    one, count, ordinal = (fresh(Value(n,'i64')) for n in ('one','tail_count','ordinal'))
    tail = replace(tail, attrs={**tail.attrs,'extent':count}, body=[
        Instruction('add',ordinal,(iv,one)),
        *[rename(i,{iv:ordinal}) for i in tail.body]])
    return [rename(first,mapping),Instruction('constant',one,attrs={'value':1}),
            Instruction('sub',count,(loop.attrs['extent'],one)),tail]
