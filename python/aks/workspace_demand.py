"""Conservative descriptor-only workspace demand, independent of operator names."""
import json
import operator

from .lowering import Value
from .workspace import ADDRESS_OPERATIONS, ADDRESS_ARGUMENT


TRUE, FALSE = ('bool', True), ('bool', False)
BINARY = dict(add=operator.add, sub=operator.sub, mul=operator.mul,
              eq=operator.eq, ne=operator.ne, lt=operator.lt, le=operator.le,
              gt=operator.gt, ge=operator.ge)


def conjunction(a, b):
    if a == FALSE or b == FALSE: return FALSE
    if a == TRUE: return b
    if b == TRUE or a == b: return a
    return ('and', a, b)


def disjunction(a, b):
    if a == TRUE or b == TRUE: return TRUE
    if a == FALSE: return b
    if b == FALSE or a == b: return a
    def flatten(item, operation):
        if item[0] == operation:
            return flatten(item[1],operation) + flatten(item[2],operation)
        return [item]
    terms = []
    for item in flatten(a,'or') + flatten(b,'or'):
        atoms = frozenset(flatten(item,'and'))
        if any(existing <= atoms for _,existing in terms): continue
        terms = [(term,existing) for term,existing in terms if not atoms <= existing]
        terms.append((item,atoms))
    result = terms[0][0]
    for item,_ in terms[1:]: result = ('or',result,item)
    return result


def values(item):
    if isinstance(item, Value): yield item
    elif isinstance(item, dict):
        for value in item.values(): yield from values(value)
    elif isinstance(item, (list, tuple)):
        for value in item: yield from values(value)


def analyze(program):
    """Keep physical offsets and numerical IR; unknown guards retain both paths."""
    if not program.workspace_bytes or program.region_plan or not program.allocations:
        return None
    capacities = {}
    for base, size, _ in program.allocations:
        if type(base) is not int or type(size) is not int or base < 0 or size < 0:
            return None
        if base + size > program.workspace_bytes: return None
        capacities[base] = max(size, capacities.get(base, 0))
    roots = {name: {base} for name, base, _, _ in program.workspace_references}
    if any(base not in capacities for refs in roots.values() for base in refs): return None
    demand = {base: FALSE for base in capacities}
    valid = True

    def mark(refs, path):
        nonlocal valid
        for base in refs:
            if base not in demand: valid = False
            else: demand[base] = disjunction(demand[base], path)

    def visit(block, known, path):
        nonlocal valid
        for ins in block:
            used = set().union(*(roots.get(v.name, set()) for v in ins.args))
            if ins.result is not None and ins.op in ADDRESS_OPERATIONS:
                roots[ins.result.name] = used
            elif ((ins.op == 'arm_packed_load' and len(ins.args) in (4, 5))
                  or (ins.op == 'arm_stream_prefetch' and len(ins.args) == 4)):
                # Only the selected address is accessed; other argument uses
                # remain unconditional and unknown selectors retain capacity.
                packed_index, selector_index = (1, 3) if ins.op == 'arm_packed_load' else (0, 2)
                selected = known.get(ins.args[selector_index])
                packed = roots.get(ins.args[packed_index].name, set())
                if not packed:
                    valid = False
                guarded = path if selected is None else conjunction(path, ('not', selected))
                mark(packed, guarded)
                mark(set().union(*(roots.get(v.name, set()) for i, v in enumerate(ins.args)
                                   if i != packed_index)), path)
            else: mark(used, path)
            mark(set().union(*(roots.get(v.name, set()) for v in values(ins.attrs))), path)
            if 'workspace' in ins.attrs:
                if type(ins.attrs['workspace']) is not int: valid = False
                else: mark({ins.attrs['workspace']}, path)
            if ins.op in ADDRESS_ARGUMENT and not roots.get(ins.args[ADDRESS_ARGUMENT[ins.op]].name):
                valid = False
            if ins.op in ('workspace_begin', 'workspace_touch'):
                mark(set(ins.attrs.get('buffers', ())) | ({ins.attrs['buffer']} if 'buffer' in ins.attrs else set()), path)
            if ins.op == 'if' and len(ins.args) == 1:
                condition = known.get(ins.args[0])
                visit(ins.body, known.copy(), conjunction(path, condition) if condition is not None else path)
            else:
                visit(ins.body, known.copy(), path)
            if ins.result is None or ins.result.dtype not in ('bool', 'i64', 'i32'): continue
            expression = None
            if ins.op == 'constant' and ins.result.name not in roots:
                value = ins.attrs.get('value')
                if ins.result.dtype == 'bool' and type(value) is bool: expression = ('bool', value)
                elif type(value) is int: expression = ('int', value)
            elif ins.op == 'stride' and type(ins.attrs.get('slot')) is int:
                expression = ('stride', ins.attrs['slot'])
            elif all(arg in known for arg in ins.args):
                args = tuple(known[arg] for arg in ins.args)
                if ins.op in BINARY and len(args) == 2: expression = (ins.op, ins.result.dtype, *args)
                elif ins.op in ('and', 'logical_and') and len(args) == 2: expression = conjunction(*args)
                elif ins.op in ('or', 'logical_or') and len(args) == 2: expression = disjunction(*args)
                elif ins.op == 'logical_not' and len(args) == 1: expression = ('not', args[0])
            if expression is not None: known[ins.result] = expression

    visit((*program.setup, *program.body), {}, TRUE)
    if not valid: return None
    result = dict(version=1, maximum=program.workspace_bytes, stride_count=program.stride_count,
                  regions=[(base+capacities[base], predicate) for base, predicate in sorted(demand.items())
                           if capacities[base]])
    if not any(predicate != TRUE for _, predicate in result['regions']): return None
    try: validate(result, program.workspace_bytes)
    except ValueError: return None
    # Artifact metadata must compare identically before and after JSON storage.
    return json.loads(json.dumps(result))


def validate(plan, maximum):
    if (type(plan) is not dict or set(plan) != {'version', 'maximum', 'stride_count', 'regions'}
            or type(plan['version']) is not int or plan['version'] != 1
            or type(plan['maximum']) is not int or plan['maximum'] != maximum
            or type(plan['stride_count']) is not int or not 0 <= plan['stride_count'] <= 4096
            or type(plan['regions']) not in (list, tuple) or not 1 <= len(plan['regions']) <= 64):
        raise ValueError('invalid workspace demand contract')
    nodes = 0

    def expression(item, depth=0):
        nonlocal nodes
        nodes += 1
        if nodes > 512 or depth > 24 or type(item) not in (list, tuple) or not item:
            raise ValueError('unbounded workspace demand expression')
        op = item[0]
        if op == 'bool' and len(item) == 2 and type(item[1]) is bool: return 'bool'
        if op == 'int' and len(item) == 2 and type(item[1]) is int and -(1<<63) <= item[1] < 1<<63: return 'int'
        if op == 'stride' and len(item) == 2 and type(item[1]) is int and 0 <= item[1] < plan['stride_count']: return 'int'
        if op == 'not' and len(item) == 2 and expression(item[1], depth+1) == 'bool': return 'bool'
        if op in ('and', 'or') and len(item) == 3:
            if all(expression(x, depth+1) == 'bool' for x in item[1:]): return 'bool'
        if op in BINARY and len(item) == 4 and item[1] in ('bool','i32','i64'):
            kinds = [expression(x, depth+1) for x in item[2:]]
            comparison = op in ('eq','ne','lt','le','gt','ge')
            compatible = kinds == ['int','int'] or (op in ('eq','ne') and kinds == ['bool','bool'])
            if compatible and comparison == (item[1] == 'bool'):
                return 'bool' if comparison else 'int'
        raise ValueError('invalid workspace demand expression')

    for region in plan['regions']:
        if (type(region) not in (list, tuple) or len(region) != 2 or type(region[0]) is not int
                or not 0 <= region[0] <= maximum or expression(region[1]) != 'bool'):
            raise ValueError('invalid workspace demand region')


def required(plan, strides):
    if len(strides) != plan['stride_count'] or any(s is not None and
            (type(s) is not int or not -(1<<63) <= s < 1<<63) for s in strides):
        raise ValueError('invalid workspace demand strides')

    def evaluate(item):
        op = item[0]
        if op in ('bool','int'): return item[1]
        if op == 'stride': return strides[item[1]]
        if op == 'not':
            value = evaluate(item[1])
            return None if value is None else not value
        if op in ('and','or'):
            a,b = evaluate(item[1]), evaluate(item[2])
            if op == 'and': return False if a is False or b is False else (True if a is True and b is True else None)
            return True if a is True or b is True else (False if a is False and b is False else None)
        a,b = evaluate(item[2]), evaluate(item[3])
        if a is None or b is None: return None
        result = BINARY[op](a,b)
        if item[1] == 'bool': return result
        bits = int(item[1][1:])
        return result if -(1<<(bits-1)) <= result < 1<<(bits-1) else None

    return max((end for end,predicate in plan['regions'] if evaluate(predicate) is not False), default=0)
