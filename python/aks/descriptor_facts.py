"""Scoped integer descriptor facts, without speculating memory operations."""
from dataclasses import dataclass, replace


def integer(value, definitions, equalities, depth=0):
    """Evaluate proven i64 arithmetic only when every intermediate fits."""
    if depth >= 32 or getattr(value, 'dtype', None) != 'i64':
        return None
    ins = definitions.get(value)
    if ins is None or ins.body:
        return None
    result = None
    if ins.op == 'constant' and not ins.args and '_workspace_base' not in ins.attrs:
        result = ins.attrs.get('value')
    elif ins.op == 'stride' and not ins.args and type(ins.attrs.get('slot')) is int:
        result = equalities.get(ins.attrs['slot'])
    elif ins.op in {'add', 'sub', 'mul'} and len(ins.args) == 2:
        a, b = (integer(arg, definitions, equalities, depth+1) for arg in ins.args)
        if a is not None and b is not None:
            result = a+b if ins.op == 'add' else a-b if ins.op == 'sub' else a*b
    return result if type(result) is int and -(1 << 63) <= result < (1 << 63) else None


def integer_bounds(value, definitions, equalities, ranges=None, depth=0):
    """Bound i64 descriptor/loop arithmetic without sampling tensor values."""
    ranges = {} if ranges is None else ranges
    cache, remaining = {}, [4096]

    def visit(node, level):
        if level >= 32 or getattr(node, 'dtype', None) != 'i64':
            return None
        key = node, level
        if key in cache:
            return cache[key]
        remaining[0] -= 1
        if remaining[0] < 0:
            return None
        result = evaluate(node, level)
        cache[key] = result
        return result

    def evaluate(node, level):
        if node in ranges:
            result = ranges[node]
        else:
            ins = definitions.get(node)
            if ins is None or ins.body:
                return None
            if ins.op == 'constant' and not ins.args and '_workspace_base' not in ins.attrs:
                result = (ins.attrs.get('value'),) * 2
            elif ins.op == 'stride' and not ins.args and type(ins.attrs.get('slot')) is int:
                result = (equalities.get(ins.attrs['slot']),) * 2
            elif ins.op in {'add', 'sub', 'mul', 'select', 'idiv', 'rem'}:
                args = ins.args[1:] if ins.op == 'select' else ins.args
                if len(args) != 2:
                    return None
                operands = [visit(arg, level+1) for arg in args]
                if any(pair is None for pair in operands):
                    return None
                (a, b), (c, d) = operands
                if ins.op == 'add':
                    result = a+c, b+d
                elif ins.op == 'sub':
                    result = a-d, b-c
                elif ins.op == 'mul':
                    products = (a*c, a*d, b*c, b*d)
                    result = min(products), max(products)
                elif ins.op == 'select':
                    result = min(a, c), max(b, d)
                elif ins.op == 'idiv' and a >= 0 and c > 0:
                    result = a//d, b//c
                elif ins.op == 'rem' and a >= 0 and c == d and c > 0:
                    result = (a % c, b % c) if a//c == b//c else (0, c-1)
                else:
                    return None
            else:
                return None
        low, high = result
        return (low, high) if type(low) is int and type(high) is int and -(1 << 63) <= low <= high < (1 << 63) else None

    return visit(value, depth)


def descriptor(value, definitions):
    ins = definitions.get(value)
    if (getattr(value, 'dtype', None) == 'i64' and ins is not None
            and ins.op == 'stride' and not ins.args and not ins.body
            and type(ins.attrs.get('slot')) is int and ins.attrs['slot'] >= 0):
        return ins.attrs['slot']
    return None


@dataclass(frozen=True)
class DescriptorFacts:
    equalities: tuple = ()
    exclusions: frozenset = frozenset()

    def assume(self, condition, definitions, truth=True):
        """Conjunctions/disjunctions imply component facts only in safe polarity."""
        remaining = [128]

        def collect(value, choice, depth=0):
            remaining[0] -= 1
            ins = definitions.get(value)
            if (remaining[0] < 0 or depth >= 32 or getattr(value, 'dtype', None) != 'bool'
                    or ins is None or ins.body):
                return None
            if ins.op == 'constant' and not ins.args and type(ins.attrs.get('value')) is bool:
                return []
            if ins.op == 'logical_not' and len(ins.args) == 1:
                return collect(ins.args[0], not choice, depth+1)
            if ins.op in {'and', 'logical_and', 'logical_or'} and len(ins.args) == 2:
                left, right = (collect(arg, choice, depth+1) for arg in ins.args)
                if left is None or right is None:
                    return None
                return left+right if choice != (ins.op == 'logical_or') else []
            if ins.op in {'eq', 'ne'} and len(ins.args) == 2:
                for a, b in (ins.args, tuple(reversed(ins.args))):
                    slot, constant = descriptor(a, definitions), integer(b, definitions, {})
                    if slot is not None and constant is not None:
                        return [(slot, constant, choice == (ins.op == 'eq'))]
            return None

        facts = collect(condition, truth)
        if facts is None:
            return self
        equalities, exclusions = dict(self.equalities), set(self.exclusions)
        for slot, constant, equal in facts:
            if equal:
                if ((slot in equalities and equalities[slot] != constant)
                        or (slot, constant) in exclusions):
                    return self
                equalities[slot] = constant
            else:
                if equalities.get(slot) == constant:
                    return self
                exclusions.add((slot, constant))
        return DescriptorFacts(tuple(sorted(equalities.items())), frozenset(exclusions))

    def unit_stride(self, value, definitions):
        known = integer(value, definitions, dict(self.equalities))
        if known is not None:
            return known == 1
        slot = descriptor(value, definitions)
        return False if slot is not None and (slot, 1) in self.exclusions else None


def specialize_reads(body, access_guard=None):
    """Annotate reads from dominating immutable guards; do not remove effects.

    An optional enclosing guard belongs to the caller's mutually exclusive
    program selection. Facts from inner branches never escape their region.
    """
    definitions, facts = {}, DescriptorFacts()
    if access_guard is not None:
        setup, condition = access_guard
        definitions = {ins.result:ins for ins in setup if ins.result is not None and not ins.body}
        facts = facts.assume(condition, definitions)

    def walk(block, available, known):
        output, available = [], dict(available)
        for ins in block:
            if ins.op == 'if_values':
                split = ins.attrs['then_count']
                left = walk(ins.body[:split], available, known.assume(ins.args[0], available))
                right = walk(ins.body[split:], available, known.assume(ins.args[0], available, False))
                ins = replace(ins, body=left+right, attrs={**ins.attrs, 'then_count':len(left)})
            elif ins.body:
                scoped = known.assume(ins.args[0], available) if ins.op == 'if' else known
                ins = replace(ins, body=walk(ins.body, available, scoped))
            elif (ins.op == 'arm_gather' and ins.attrs.get('affine_view') and len(ins.args) == 5
                  and not ins.attrs.get('unit_stride') and not ins.attrs.get('non_unit_stride')):
                unit = known.unit_stride(ins.args[3], available)
                if unit is not None:
                    ins = replace(ins, attrs={**ins.attrs, 'unit_stride' if unit else 'non_unit_stride':True})
            output.append(ins)
            if ins.result is not None and not ins.body:
                available[ins.result] = ins
        return output

    return walk(body, definitions, facts)
