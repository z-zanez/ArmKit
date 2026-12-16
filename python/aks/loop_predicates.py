"""Prove whole-loop integer predicates before selecting an unmasked fast path."""
from dataclasses import replace

from .lowering import Instruction, Value, iter_values


def walk(block):
    for ins in block:
        yield ins
        yield from walk(ins.body)


def lower(program):
    """Version short static reductions; preserve masks and wrapping fallbacks.

    Only pure integer bounds are evaluated outside the loop. Every narrowed
    intermediate must fit its signed type before the fast branch can execute.
    Floating arithmetic, stores and accumulation order stay inside either loop.
    """
    names = {v.name for ins in walk([*program.setup, *program.body])
             for v in iter_values((ins.result, ins.args, ins.attrs))}
    serial, changed = 0, False

    def fresh(dtype):
        nonlocal serial
        while True:
            name = 'loop_guard_' + str(serial)
            serial += 1
            if name not in names:
                names.add(name)
                return Value(name, dtype)

    def version(loop, available):
        extent = loop.attrs.get('extent')
        if (loop.op != 'reduce_group' or type(extent) is not int or not 4 <= extent <= 4096
                or any(i.body and i.op not in {'if', 'if_value', 'if_values'}
                       for i in walk(loop.body)) or len(tuple(walk(loop.body))) > 1200):
            return None
        definitions = {i.result:i for i in loop.body if i.result is not None and not i.body}
        varying = {loop.attrs['iv'], *loop.attrs.get('accs', ())}
        local_values = {v for i in walk(loop.body)
                        for v in ((i.result,) if i.result is not None else ())}
        local_values.update(varying)
        pending, checks, memo, constants = [], [], {}, {}

        def emit(op, dtype, *args, **attrs):
            result = fresh(dtype)
            pending.append(Instruction(op, result, args, attrs))
            return result

        def const(number):
            if number not in constants:
                constants[number] = emit('constant', 'i64', value=number)
            return constants[number]

        def exact(value, minimum, maximum):
            widened = value if value.dtype == 'i64' else emit('cast', 'i64', value)
            return widened, widened, minimum, maximum, False

        def bounded(low, high, minimum, maximum, dtype, depends):
            if minimum < -(2**63) or maximum >= 2**63:
                raise ValueError('unbounded wide arithmetic')
            if dtype == 'i32':
                # Wide bounds describe the original value only when every
                # intermediate cast/add/multiply avoids signed wraparound.
                if minimum < -(2**31):
                    checks.append(emit('ge', 'bool', low, const(-(2**31))))
                if maximum >= 2**31:
                    checks.append(emit('le', 'bool', high, const(2**31-1)))
                minimum, maximum = max(minimum, -(2**31)), min(maximum, 2**31-1)
            return low, high, minimum, maximum, depends

        def interval(value, depth=0):
            if depth > 24 or value.dtype not in {'i32', 'i64'}:
                raise ValueError('not a bounded integer expression')
            if value in memo:
                return memo[value]
            if value == loop.attrs['iv']:
                result = const(0), const(extent-1), 0, extent-1, True
            else:
                ins = definitions.get(value) if value in local_values else available.get(value)
                if ins is not None and ins.op == 'constant':
                    number = ins.attrs['value']
                    if type(number) is not int:
                        raise ValueError('noninteger constant')
                    result = const(number), const(number), number, number, False
                elif value not in local_values:
                    bits = 32 if value.dtype == 'i32' else 64
                    result = exact(value, -(2**(bits-1)), 2**(bits-1)-1)
                elif ins is not None and ins.op == 'cast' and ins.args[0].dtype in {'i32', 'i64'}:
                    lo, hi, mn, mx, dep = interval(ins.args[0], depth+1)
                    result = bounded(lo, hi, mn, mx, value.dtype, dep)
                elif ins is not None and ins.op in {'add', 'sub', 'mul'}:
                    a, b = (interval(v, depth+1) for v in ins.args)
                    al, ah, amin, amax, ad = a
                    bl, bh, bmin, bmax, bd = b
                    if ins.op == 'add':
                        mn, mx = amin+bmin, amax+bmax
                        pairs = (al, bl), (ah, bh)
                    elif ins.op == 'sub':
                        mn, mx = amin-bmax, amax-bmin
                        pairs = (al, bh), (ah, bl)
                    else:
                        if amin != amax and bmin != bmax:
                            raise ValueError('nonconstant multiplier')
                        if amin == amax:
                            al, ah, amin, amax, bl, bh, bmin, bmax = bl, bh, bmin, bmax, al, ah, amin, amax
                        mn, mx = sorted((amin*bmin, amax*bmin))
                        pairs = ((al, bl), (ah, bl)) if bmin >= 0 else ((ah, bl), (al, bl))
                    if mn < -(2**63) or mx >= 2**63:
                        raise ValueError('wide arithmetic overflow')
                    low = emit(ins.op, 'i64', *pairs[0])
                    high = low if pairs[0] == pairs[1] else emit(ins.op, 'i64', *pairs[1])
                    result = bounded(low, high, mn, mx, value.dtype, ad or bd)
                else:
                    raise ValueError('unsupported induction dependency')
            memo[value] = result
            return result

        replacements = {}
        try:
            for ins in loop.body:
                if ins.op != 'select' or ins.result.dtype != 'vpred':
                    continue
                condition, yes, no = ins.args
                compare, empty = definitions.get(condition), definitions.get(no) or available.get(no)
                if compare is None or compare.op not in {'lt', 'le', 'gt', 'ge'}:
                    continue
                if empty is None or empty.op != 'arm_predicate':
                    continue
                zero = definitions.get(empty.args[0]) or available.get(empty.args[0])
                if zero is None or zero.op != 'constant' or zero.attrs['value'] != 0:
                    continue
                a, b = (interval(v) for v in compare.args)
                if not (a[4] or b[4]):
                    continue
                if compare.op in {'lt', 'le'}:
                    args = a[1], b[0]
                else:
                    args = a[0], b[1]
                checks.append(emit(compare.op, 'bool', *args))
                replacements[ins.result] = yes
        except ValueError:
            return None
        if len(replacements) < 2 or len(pending) > 256:
            return None
        condition = checks[0]
        for check in checks[1:]:
            condition = emit('logical_and', 'bool', condition, check)

        def clone(hot):
            # Traversal order is stable across interpreters; set order is not.
            # Temporary naming is part of exported source identity.
            defined = {}
            for ins in walk([loop]):
                if ins.result is not None:
                    defined.setdefault(ins.result, None)
                for key in ('iv', 'acc', 'accs', 'results'):
                    for value in iter_values(ins.attrs.get(key)):
                        defined.setdefault(value, None)
            mapping = {v:fresh(v.dtype) for v in defined}

            def remap(value):
                if isinstance(value, Value):
                    if hot and value in replacements:
                        return remap(replacements[value])
                    return mapping.get(value, value)
                if isinstance(value, tuple):
                    return tuple(remap(v) for v in value)
                if isinstance(value, list):
                    return [remap(v) for v in value]
                if isinstance(value, dict):
                    return {k:remap(v) for k,v in value.items()}
                return value

            def block(items):
                result = []
                for ins in items:
                    if hot and ins.result in replacements:
                        continue
                    attrs, body = remap(ins.attrs), ins.body
                    if 'then_count' in ins.attrs:
                        split = ins.attrs['then_count']
                        first, second = block(body[:split]), block(body[split:])
                        body, attrs = first+second, {**attrs, 'then_count':len(first)}
                    else:
                        body = block(body)
                    result.append(replace(ins, result=remap(ins.result), args=remap(ins.args),
                                          attrs=attrs, body=body))
                return result
            return block([loop])[0], tuple(remap(v) for v in loop.attrs['results'])

        hot, yes = clone(True)
        cold, no = clone(False)
        branch = Instruction('if_values', args=(condition, *yes, *no),
            attrs={'results':loop.attrs['results'], 'then_count':1,
                   'bounded_loop_guards':len(replacements)}, body=[hot, cold])
        return [*pending, branch]

    def process(block, available, boundaries=None, resets=()):
        nonlocal changed
        result, available = [], dict(available)
        for index, ins in enumerate(block):
            if boundaries is not None:
                boundaries.append(len(result))
            if index in resets:
                available = {}
            if ins.attrs.get('bounded_loop_guards'):
                result.append(ins)
                continue
            replacement = version(ins, available)
            if replacement is not None:
                result.extend(replacement)
                changed = True
                continue
            if ins.body:
                boundary = next((key for key in ('then_count', 'condition_count') if key in ins.attrs), None)
                if boundary is not None:
                    split = ins.attrs[boundary]
                    a, condition_values = process(ins.body[:split], available)
                    b, _ = process(ins.body[split:], condition_values if boundary == 'condition_count' else available)
                    ins = replace(ins, body=a+b, attrs={**ins.attrs, boundary:len(a)})
                else:
                    nested, _ = process(ins.body, {} if ins.op in {'vector_phase', 'arm_tile', 'arm_stream'} else available)
                    ins = replace(ins, body=nested)
            result.append(ins)
            if ins.result is not None and not ins.body:
                available[ins.result] = ins
        if boundaries is not None:
            boundaries.append(len(result))
        return result, available

    boundaries = []
    resets = {i for p in program.preparations for i in (p.start, p.stop)}
    setup, available = process(program.setup, {}, boundaries, resets)
    body, _ = process(program.body, available)
    if not changed:
        return program
    preparations = tuple(replace(p, start=boundaries[p.start], stop=boundaries[p.stop]) for p in program.preparations)
    return replace(program, setup=setup, body=body, preparations=preparations)
