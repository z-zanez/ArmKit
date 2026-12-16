"""Remove coordinate division only when counted-loop bounds prove it redundant."""
from dataclasses import replace

from .lowering import Value


_MIN, _MAX = -(2**63), 2**63 - 1


def simplify_coordinates(body, setup=()):
    def add(left, right, scale=1):
        terms = dict(left[0])
        for key, value in right[0].items():
            terms[key] = terms.get(key, 0) + scale * value
        return {k: v for k, v in terms.items() if v}, left[1] + scale * right[1]

    def bound(form, ranges, loops, upper):
        terms, constant = dict(form[0]), form[1]
        # Substitute inner induction bounds first, allowing low + (high-low)
        # to cancel before interval evaluation loses their relationship.
        for iv, extent in reversed(loops):
            coefficient = terms.pop(iv, 0)
            if coefficient and (coefficient > 0) == upper:
                terms, constant = add((terms, constant),
                                      (extent[0], extent[1] - 1), coefficient)
        for value, coefficient in terms.items():
            low, high = ranges.get(value, (_MIN, _MAX))
            constant += coefficient * (high if (coefficient > 0) == upper else low)
        return constant

    def span(form, ranges, loops):
        return bound(form, ranges, loops, False), bound(form, ranges, loops, True)

    def walk(block, forms, ranges, loops, comparisons):
        forms, ranges, comparisons = dict(forms), dict(ranges), dict(comparisons)
        result = []
        for ins in block:
            updated, form, limits = ins, None, None
            if ins.op == 'for':
                extent, iv = ins.attrs.get('extent'), ins.attrs.get('iv')
                count = ({}, extent) if type(extent) is int else forms.get(extent)
                if isinstance(iv, Value) and iv.dtype == 'i64' and count is not None:
                    low, high = span(count, ranges, loops)
                    if _MIN <= low <= high <= _MAX and high > 0:
                        local, domain = dict(forms), dict(ranges)
                        local[iv], domain[iv] = ({iv: 1}, 0), (0, high - 1)
                        updated = replace(ins, body=walk(ins.body, local, domain,
                                                       (*loops, (iv, count)), comparisons))
                # Unknown counted loops retain their original body.
            elif ins.op in {'if', 'if_value', 'if_values'}:
                if ins.op == 'if_values':
                    split = ins.attrs['then_count']
                    updated = replace(ins, body=walk(ins.body[:split], forms, ranges, loops, comparisons)
                                      + walk(ins.body[split:], forms, ranges, loops, comparisons))
                else:
                    updated = replace(ins, body=walk(ins.body, forms, ranges, loops, comparisons))
            elif ins.op == 'while':
                # Loop-carried registers may change. Relearn body-local facts;
                # retain only immutable scalar literals from its enclosing scope.
                literals = {v: f for v, f in forms.items() if not f[0]}
                updated = replace(ins, body=walk(ins.body, literals, {}, (), {}))

            value = ins.result
            args = ins.args
            if value is not None and not ins.body:
                if ins.op in {'lt', 'le', 'gt', 'ge'} and len(args) == 2:
                    comparisons[value] = (ins.op, *args)
                if value.dtype == 'i64':
                    if ins.op == 'constant' and type(ins.attrs.get('value')) is int:
                        if '_workspace_base' not in ins.attrs:
                            form = {}, ins.attrs['value']
                    elif ins.op == 'cast' and args[0].dtype == 'i64':
                        form = forms.get(args[0])
                    elif ins.op == 'cast' and args[0].dtype in {'i32', 'i8', 'u8', 'bool'}:
                        limits = {'i32': (-2**31, 2**31-1), 'i8': (-128, 127),
                                  'u8': (0, 255), 'bool': (0, 1)}[args[0].dtype]
                    elif ins.op in {'add', 'sub', 'mul'} and all(a in forms for a in args):
                        left, right = (forms[a] for a in args)
                        if ins.op in {'add', 'sub'}:
                            form = add(left, right, 1 if ins.op == 'add' else -1)
                        elif not left[0] or not right[0]:
                            operand, factor = (right, left[1]) if not left[0] else (left, right[1])
                            form = {k: v * factor for k, v in operand[0].items()}, operand[1] * factor
                    elif ins.op == 'select' and all(a in forms for a in args[1:]):
                        a, b = (span(forms[v], ranges, loops) for v in args[1:])
                        limits = min(a[0], b[0]), max(a[1], b[1])
                        condition = comparisons.get(args[0])
                        if condition and set(condition[1:]) == set(args[1:]):
                            maximum = condition[0] in {'gt', 'ge'}
                            if condition[1] != args[1]:
                                maximum = not maximum
                            operation = max if maximum else min
                            limits = operation(a[0], b[0]), operation(a[1], b[1])
                    elif ins.op in {'rem', 'idiv'} and all(a in forms for a in args):
                        numerator, divisor = (forms[a] for a in args)
                        low, high = span(numerator, ranges, loops)
                        if not divisor[0] and divisor[1] > 0 and 0 <= low <= high <= _MAX:
                            size = divisor[1]
                            if high < size:
                                if ins.op == 'rem':
                                    updated = replace(ins, op='cast', args=(args[0],), attrs={})
                                    form = numerator
                                else:
                                    updated = replace(ins, op='constant', args=(), attrs={'value': 0})
                                    form = {}, 0
                            elif ins.op == 'rem':
                                limits = 0, size - 1
                            else:
                                limits = low // size, high // size
                    if form is not None:
                        low, high = span(form, ranges, loops)
                        if not _MIN <= low <= high <= _MAX:
                            form = None
                    if form is None:
                        form = {value: 1}, 0
                        limits = limits if limits is not None and _MIN <= limits[0] <= limits[1] <= _MAX else (_MIN, _MAX)
                        ranges[value] = limits
                    forms[value] = form
            result.append(updated)
        return result

    # Process setup for facts, but keep its instruction positions intact.
    # Running both together allows the setup prefix to establish literal facts.
    combined = walk([*setup, *body], {}, {}, (), {})
    return combined[len(setup):]
