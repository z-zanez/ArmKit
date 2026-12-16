"""Trim provably inactive suffixes from affine guarded ordinary loops."""
from dataclasses import replace

from .lowering import Value


_LIMIT = 2**63


def tighten_loop_bounds(lowerer, body, setup=()):
    """Keep effects inside their guard; never move loads or reduction updates.

    Facts describe mathematical i64 affine expressions only after proving every
    intermediate fits its representation over the enclosing static loop domain.
    Unknown values, dynamic loops and merged control-region results are opaque.
    Setup instruction positions remain unchanged for preparation metadata.
    """
    def interval(form, ranges):
        terms, constant = form
        low = high = constant
        for value, coefficient in terms.items():
            if value not in ranges:
                return None
            a, b = ranges[value]
            low += coefficient * (a if coefficient >= 0 else b)
            high += coefficient * (b if coefficient >= 0 else a)
        return (low, high) if -_LIMIT <= low <= high < _LIMIT else None

    def combine(left, right, sign=1):
        terms = dict(left[0])
        for value, coefficient in right[0].items():
            terms[value] = terms.get(value, 0) + sign * coefficient
        return {v:c for v,c in terms.items() if c}, left[1] + sign * right[1]

    def learn(ins, facts, ranges):
        if ins.result is None or ins.result.dtype != 'i64' or ins.body:
            return
        form = None
        if ins.op == 'constant' and type(ins.attrs.get('value')) is int:
            form = {}, ins.attrs['value']
        elif len(ins.args) == 2 and all(arg in facts for arg in ins.args):
            left, right = (facts[arg] for arg in ins.args)
            if ins.op in {'add', 'sub'}:
                form = combine(left, right, 1 if ins.op == 'add' else -1)
            elif ins.op == 'mul' and (not left[0] or not right[0]):
                value, factor = (right, left[1]) if not left[0] else (left, right[1])
                form = {v:c*factor for v,c in value[0].items()}, value[1]*factor
        if form is not None and interval(form, ranges) is not None:
            facts[ins.result] = form

    def trim(loop, facts, ranges):
        extent, iv = loop.attrs.get('extent'), loop.attrs.get('iv')
        if (type(extent) is not int or not 0 < extent < _LIMIT or not isinstance(iv, Value)
                or iv.dtype != 'i64' or loop.result is not None or loop.args or not loop.body):
            return [], loop
        prefix, guard = loop.body[:-1], loop.body[-1]
        if guard.op != 'if' or guard.result is not None or len(guard.args) != 1:
            return [], loop
        local, domain = dict(facts), dict(ranges)
        local[iv], domain[iv] = ({iv:1}, 0), (0, extent-1)
        conditions = {}
        for ins in prefix:
            if ins.body or ins.result is None:
                return [], loop
            if ins.result.dtype == 'i64':
                learn(ins, local, domain)
                if ins.result not in local:
                    return [], loop
            elif (ins.op == 'lt' and ins.result.dtype == 'bool' and len(ins.args) == 2
                  and all(arg in local for arg in ins.args)):
                conditions[ins.result] = ins
            else:
                return [], loop
        test = conditions.get(guard.args[0])
        if test is None:
            return [], loop
        difference = combine(local[test.args[1]], local[test.args[0]], -1)
        terms, constant = difference
        step = -terms.get(iv, 0)
        if step <= 0:
            return [], loop
        offset = {v:c for v,c in terms.items() if v != iv}, constant
        bounds = interval(offset, ranges)
        if bounds is None or bounds[0] >= step*extent:
            return [], loop
        # Ceiling division is emitted only for a nonnegative, bounded numerator.
        if max(0, bounds[1]) + step-1 >= _LIMIT or step >= _LIMIT:
            return [], loop
        preheader = []
        if not offset[0]:
            bound = max(0, min(extent, (constant+step-1)//step))
        else:
            if not -_LIMIT <= constant < _LIMIT:
                return [], loop
            partial = ({}, constant)
            for variable, coefficient in offset[0].items():
                if not -_LIMIT <= coefficient < _LIMIT:
                    return [], loop
                term = ({variable:coefficient}, 0)
                partial = combine(partial, term)
                if interval(term, ranges) is None or interval(partial, ranges) is None:
                    return [], loop
            value = lowerer.const(preheader, constant)
            for variable, coefficient in offset[0].items():
                term = variable
                if coefficient != 1:
                    term = lowerer.emit(preheader, 'mul', 'i64', variable, lowerer.const(preheader, coefficient))
                value = lowerer.emit(preheader, 'add', 'i64', value, term)
            zero = lowerer.const(preheader, 0)
            positive = lowerer.emit(preheader, 'gt', 'bool', value, zero)
            value = lowerer.emit(preheader, 'select', 'i64', positive, value, zero)
            numerator = lowerer.emit(preheader, 'add', 'i64', value, lowerer.const(preheader, step-1))
            count = lowerer.emit(preheader, 'idiv', 'i64', numerator, lowerer.const(preheader, step))
            maximum = lowerer.const(preheader, extent)
            small = lowerer.emit(preheader, 'lt', 'bool', count, maximum)
            bound = lowerer.emit(preheader, 'select', 'i64', small, count, maximum)
        return preheader, replace(loop, attrs={**loop.attrs, 'extent':bound})

    def walk(block, facts, ranges):
        facts, result = dict(facts), []
        for ins in block:
            preheader, replacement = [], ins
            if ins.op == 'for':
                preheader, replacement = trim(ins, facts, ranges)
                extent, iv = ins.attrs.get('extent'), ins.attrs.get('iv')
                if type(extent) is int and 0 < extent < _LIMIT and isinstance(iv, Value):
                    local, domain = dict(facts), dict(ranges)
                    local[iv], domain[iv] = ({iv:1}, 0), (0, extent-1)
                    replacement = replace(replacement, body=walk(ins.body, local, domain))
            elif ins.op == 'if':
                replacement = replace(ins, body=walk(ins.body, facts, ranges))
            elif ins.op == 'if_values':
                split = ins.attrs['then_count']
                yes = walk(ins.body[:split], facts, ranges)
                no = walk(ins.body[split:], facts, ranges)
                replacement = replace(ins, body=yes + no, attrs={**ins.attrs, 'then_count': len(yes)})
            elif (ins.op == 'arm_predicate' and len(ins.args) == 1
                  and lowerer.schedule.matrix_engine == 'sve'
                  and type(getattr(lowerer, 'lanes', None)) is int and lowerer.lanes > 0
                  and ins.args[0] in facts):
                extent = interval(facts[ins.args[0]], ranges)
                if extent is not None and extent[0] >= lowerer.lanes:
                    replacement = replace(ins, attrs={**ins.attrs, 'proven_full': True})
            result.extend(preheader)
            result.append(replacement)
            learn(ins, facts, ranges)
        return result

    facts = {}
    for ins in setup:
        learn(ins, facts, {})
    return walk(body, facts, {})
