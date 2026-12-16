"""Bounded specialization of a private loop on an already evaluated guard."""

from dataclasses import replace

from .lowering import Instruction, Value


def unswitch_private_loop(lowerer, loop, condition, setup, *, instruction_limit=2048):
    """Duplicate one private loop without moving loads or changing effect order.

    The caller owns a synchronization-free private loop. Only a preheader guard
    derived from immutable stride descriptors and constants may select a copy.
    Both copies use fresh SSA names; their workspace annotations remain intact.
    """
    definitions = {i.result: i for i in setup if i.result is not None and not i.body}
    pure = {'constant', 'stride', 'and', 'logical_and', 'logical_or', 'logical_not',
            'eq', 'ne', 'lt', 'le', 'gt', 'ge'}

    def invariant(value, visiting):
        if not isinstance(value, Value):
            return True
        instruction = definitions.get(value)
        if instruction is None or instruction.op not in pure or value in visiting:
            return False
        return all(invariant(arg, visiting | {value}) for arg in instruction.args)

    def flatten(block):
        return tuple(i for ins in block for i in (ins, *flatten(ins.body)))

    items = flatten([loop])
    if (loop.op != 'for' or condition.dtype != 'bool' or not invariant(condition, set())
            or len(items) > instruction_limit
            or any(i.op in {'while', 'arm_stream', 'arm_tile'} for i in items)):
        return None
    # Do not accept a guard redefined by a loop binder, including attribute SSA.
    def bound(ins):
        values = [ins.result]
        if ins.op in {'for', 'reduce', 'reduce_group'}:
            values.append(ins.attrs['iv'])
        if ins.op == 'reduce':
            values.append(ins.attrs['acc'])
        if ins.op == 'reduce_group':
            values.extend(ins.attrs['accs'])
            values.extend(ins.attrs['results'])
        if ins.op == 'if_values':
            values.extend(ins.attrs['results'])
        return tuple(v for v in values if isinstance(v, Value))

    if condition in {v for ins in items for v in bound(ins)}:
        return None

    def version(choice):
        names = {v: lowerer.value(v.dtype) for ins in items for v in bound(ins)}
        aliases, known = {}, {condition: choice}

        def mapped(value):
            if isinstance(value, Value):
                if value in aliases:
                    return mapped(aliases[value])
                return names.get(value, value)
            if isinstance(value, tuple): return tuple(mapped(v) for v in value)
            if isinstance(value, list): return [mapped(v) for v in value]
            if isinstance(value, dict): return {k: mapped(v) for k, v in value.items()}
            return value

        def truth(value):
            if value in aliases: return truth(aliases[value])
            return known.get(value)

        def walk(block):
            output = []
            for ins in block:
                if ins.op == 'if_values':
                    split, results = ins.attrs['then_count'], ins.attrs['results']
                    choice = truth(ins.args[0])
                    if choice is not None:
                        branch = ins.body[:split] if choice else ins.body[split:]
                        output.extend(walk(branch))
                        start = 1 if choice else 1 + len(results)
                        aliases.update(zip(results, ins.args[start:start + len(results)]))
                    else:
                        yes, no = walk(ins.body[:split]), walk(ins.body[split:])
                        output.append(replace(ins, args=mapped(ins.args),
                            attrs={**mapped(ins.attrs), 'then_count': len(yes)}, body=yes + no))
                    continue
                if ins.op == 'if' and truth(ins.args[0]) is not None:
                    if truth(ins.args[0]): output.extend(walk(ins.body))
                    continue
                if ins.op == 'select' and truth(ins.args[0]) is not None:
                    aliases[ins.result] = ins.args[1 if truth(ins.args[0]) else 2]
                    continue
                folded = None
                if ins.result is not None and ins.result.dtype == 'bool':
                    if ins.op == 'constant': folded = ins.attrs['value']
                    elif ins.op == 'logical_not' and truth(ins.args[0]) is not None:
                        folded = not truth(ins.args[0])
                    elif ins.op in {'and', 'logical_and', 'logical_or'}:
                        left, right = (truth(arg) for arg in ins.args)
                        absorbing = ins.op == 'logical_or'
                        if left is absorbing or right is absorbing:
                            folded = absorbing
                        elif left is not None:
                            aliases[ins.result] = ins.args[1]
                            continue
                        elif right is not None:
                            aliases[ins.result] = ins.args[0]
                            continue
                if folded is not None:
                    known[ins.result] = bool(folded)
                    output.append(Instruction('constant', mapped(ins.result), attrs={'value': bool(folded)}))
                else:
                    body = walk(ins.body)
                    output.append(replace(ins, result=mapped(ins.result), args=mapped(ins.args),
                                          attrs=mapped(ins.attrs), body=body))
            return output

        return walk([loop])

    result = [Instruction('if', args=(condition,), body=version(True))]
    opposite = lowerer.emit(result, 'logical_not', 'bool', condition)
    result.append(Instruction('if', args=(opposite,), body=version(False)))
    return result
