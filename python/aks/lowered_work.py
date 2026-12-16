"""Bounded execution counts for structured lowered IR, not native instructions.

Walk bounded region intervals with scalar metadata and loop-index facts.
Unknown trip counts keep unknown upper bounds; branches are alternatives, not
both executed paths. No tensor contents are sampled and no loops are expanded.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Count:
    lower: int = 0
    upper: int | None = 0

    def add(self, other):
        return Count(self.lower + other.lower,
                     None if self.upper is None or other.upper is None else self.upper + other.upper)

    def scale(self, lower, upper):
        high = (0 if self.upper == 0 or upper == 0 else
                None if self.upper is None or upper is None else self.upper * upper)
        return Count(self.lower * lower, high)


def _join(left, right):
    return None if left is None or right is None else (min(left[0], right[0]), max(left[1], right[1]))


def _fit(pair, dtype):
    if pair is None or dtype not in ('bool', 'i32', 'i64'):
        return None
    lo, hi = pair
    bits = 1 if dtype == 'bool' else int(dtype[1:])
    lower, upper = (0, 1) if dtype == 'bool' else (-(1 << (bits-1)), (1 << (bits-1))-1)
    return (lo, hi) if type(lo) is int and type(hi) is int and lower <= lo <= hi <= upper else None


def _comparison(op, left, right):
    a, b = left
    c, d = right
    if op in ('gt', 'ge'):
        a, b, c, d = c, d, a, b
    if op in ('lt', 'gt'):
        return (1, 1) if b < c else (0, 0) if a >= d else (0, 1)
    if op in ('le', 'ge'):
        return (1, 1) if b <= c else (0, 0) if a > d else (0, 1)
    result = (1, 1) if a == b == c == d else (0, 0) if b < c or d < a else (0, 1)
    return (1-result[1], 1-result[0]) if op == 'ne' else result


def _predicate_truth(value, known, definitions):
    """Prove any-active from bounded leading lanes, without sampling data.

    Bounds describe a guaranteed active prefix and a possible active prefix.
    They are clamped by the actual vector length at execution; positivity and
    emptiness are valid for every supported nonzero length. Unknown predicates
    can contain arbitrary holes, so their guaranteed prefix is empty.
    """
    remaining, memo, vectors = [64], {}, {}
    def maximum(a, b):
        return None if a is None or b is None else max(a, b)
    def minimum(*values):
        finite = [v for v in values if v is not None]
        return min(finite) if finite else None
    def vector(current, predicate, lanes, depth):
        key = current, predicate, lanes
        if key in vectors:
            return vectors[key]
        if (remaining[0] <= 0 or depth > 24 or current not in known
                or getattr(current, 'dtype', None) != 'vi32'):
            return None
        remaining[0] -= 1
        vectors[key] = None
        ins = definitions.get(current)
        result = None
        if ins is None:
            return None
        if ins.op == 'arm_splat_i32' and len(ins.args) == 1:
            if ins.args[0].dtype == 'i32':
                result = known.get(ins.args[0])
        elif ins.op == 'arm_index_i32' and len(ins.args) == 2:
            start, step = (known.get(arg) for arg in ins.args)
            if (all(arg.dtype == 'i32' for arg in ins.args)
                    and start is not None and step is not None):
                offsets = [lane * stride for lane in lanes for stride in step]
                result = start[0] + min(offsets), start[1] + max(offsets)
        elif ins.op in ('arm_integer_add', 'arm_integer_sub', 'arm_integer_mul') and len(ins.args) == 3:
            mask, left, right = ins.args
            # Inactive arithmetic lanes are unspecified. Only use values under
            # the same mask or within a proven active prefix of the producer.
            if mask == predicate or bounds(mask, depth+1)[0] > lanes[1]:
                a = vector(left, predicate, lanes, depth+1)
                b = vector(right, predicate, lanes, depth+1)
                if a is not None and b is not None:
                    if ins.op == 'arm_integer_add':
                        result = a[0]+b[0], a[1]+b[1]
                    elif ins.op == 'arm_integer_sub':
                        result = a[0]-b[1], a[1]-b[0]
                    else:
                        products = [x*y for x in a for y in b]
                        result = min(products), max(products)
        vectors[key] = _fit(result, 'i32')
        return vectors[key]
    def bounds(current, depth=0):
        if current in memo:
            return memo[current]
        unknown = (0, None)
        if (remaining[0] <= 0 or depth > 24 or current not in known
                or getattr(current, 'dtype', None) != 'vpred'):
            return unknown
        remaining[0] -= 1
        memo[current] = unknown
        ins = definitions.get(current)
        if ins is None:
            return unknown
        result = unknown
        if ins.op == 'arm_predicate' and len(ins.args) == 1:
            span = known.get(ins.args[0])
            if span is not None:
                result = max(0, span[0]), max(0, span[1])
        elif ins.op == 'arm_full_predicate':
            result = 1, None
        elif ins.op in tuple('arm_integer_'+op for op in ('lt', 'le', 'gt', 'ge', 'eq', 'ne')) and len(ins.args) == 3:
            predicate, left, right = ins.args
            pg = bounds(predicate, depth+1)
            result = 0, pg[1]
            if pg[0] > 0:
                a = vector(left, predicate, (0, 0), depth+1)
                b = vector(right, predicate, (0, 0), depth+1)
                if a is not None and b is not None and _comparison(ins.op[12:], a, b) == (1, 1):
                    result = 1, pg[1]
            if result[0] == 0 and pg[1] is not None and pg[1] > 0:
                a = vector(left, predicate, (0, pg[1]-1), depth+1)
                b = vector(right, predicate, (0, pg[1]-1), depth+1)
                if a is not None and b is not None and _comparison(ins.op[12:], a, b) == (0, 0):
                    result = 0, 0
        elif ins.op in ('arm_logical_and', 'arm_logical_or') and len(ins.args) == 3:
            pg, a, b = (bounds(arg, depth+1) for arg in ins.args)
            if ins.op == 'arm_logical_and':
                result = min(pg[0], a[0], b[0]), minimum(pg[1], a[1], b[1])
            else:
                result = min(pg[0], max(a[0], b[0])), minimum(pg[1], maximum(a[1], b[1]))
        elif ins.op == 'arm_logical_not' and len(ins.args) == 2:
            pg, a = (bounds(arg, depth+1) for arg in ins.args)
            if ins.args[0] == ins.args[1]:
                result = 0, 0
            elif a[1] == 0:
                result = pg
            else:
                result = 0, pg[1]
        elif ins.op == 'select' and len(ins.args) == 3:
            condition = known.get(ins.args[0])
            a, b = (bounds(arg, depth+1) for arg in ins.args[1:])
            result = (a if condition == (1, 1) else b if condition == (0, 0)
                      else (min(a[0], b[0]), maximum(a[1], b[1])))
        memo[current] = result
        return result
    low, high = bounds(value)
    return (1, 1) if low > 0 else (0, 0) if high == 0 else None


def _scalar(ins, known, definitions, strides, inputs):
    dtype = getattr(ins.result, 'dtype', None)
    if dtype not in ('bool', 'i32', 'i64'):
        return None
    values = [known.get(arg) for arg in ins.args]
    op, result = ins.op, None
    if op == 'constant' and '_workspace_base' not in ins.attrs:
        value = ins.attrs.get('value')
        if type(value) in (int, bool): result = (int(value), int(value))
    elif op == 'stride':
        value = strides.get(ins.attrs.get('slot'))
        if type(value) is int: result = (value, value)
    elif op == 'load' and len(values) == 1 and values[0] == (0, 0):
        result = inputs.get(ins.attrs.get('input'))
    elif op == 'select' and len(values) == 3:
        condition, left, right = values
        result = (right if condition == (0, 0) else left if condition == (1, 1) else _join(left, right))
        comparison = definitions.get(ins.args[0])
        if condition not in ((0,0),(1,1)) and left is not None and right is not None and comparison is not None:
            direct, reverse = tuple(ins.args[1:]), tuple(reversed(ins.args[1:]))
            if comparison.op in ('lt','le','gt','ge') and comparison.args in (direct,reverse):
                minimum = (comparison.op in ('lt','le')) == (comparison.args == direct)
                operation = min if minimum else max
                result = operation(left[0],right[0]),operation(left[1],right[1])
    elif op == 'cast' and len(values) == 1:
        result = values[0]
    elif op == 'arm_any' and len(ins.args) == 1:
        result = _predicate_truth(ins.args[0], known, definitions)
    elif op == 'logical_not' and len(values) == 1 and values[0] is not None:
        a, b = values[0]
        if 0 <= a <= b <= 1: result = 1-b, 1-a
    elif len(values) == 2 and all(value is not None for value in values):
        (a,b), (c,d) = values
        if op == 'add': result = a+c, b+d
        elif op == 'sub': result = a-d, b-c
        elif op == 'mul':
            products = (a*c,a*d,b*c,b*d)
            result = min(products), max(products)
        elif op == 'minimum': result = min(a,c), min(b,d)
        elif op == 'maximum': result = max(a,c), max(b,d)
        elif op in ('idiv', 'trunc_div') and c > 0 and a >= 0:
            result = a//d, b//c
        elif op == 'trunc_div' and a == b and c == d and c:
            value = (abs(a)//abs(c)) * (-1 if (a < 0) != (c < 0) else 1)
            result = value, value
        elif op == 'rem' and a >= 0 and c == d and c > 0:
            result = (a%c,b%c) if a//c == b//c else (0,c-1)
        elif op in ('lt','le','gt','ge','eq','ne'):
            result = _comparison(op, (a,b), (c,d))
        elif op in ('and','or','logical_and','logical_or','logical_xor') and 0 <= a <= b <= 1 and 0 <= c <= d <= 1:
            if op in ('and','logical_and'): result = a*c,b*d
            elif op in ('or','logical_or'): result = max(a,c),max(b,d)
            elif a==b and c==d: result = a^c,a^c
            else: result = 0,1
    return _fit(result, dtype)


def _branch_facts(condition, truth, known, definitions):
    """Refine integer envelopes inside one branch; never infer tensor contents."""
    local = dict(known)
    pending, visited = [(condition, truth)], set()
    for _ in range(64):
        if not pending:
            break
        value, selected = pending.pop()
        if (value, selected) in visited or getattr(value, 'dtype', None) != 'bool':
            continue
        visited.add((value, selected))
        local[value] = (int(selected), int(selected))
        ins = definitions.get(value)
        if ins is None:
            continue
        if ins.op == 'logical_not' and len(ins.args) == 1:
            pending.append((ins.args[0], not selected))
        elif ((ins.op in ('and', 'logical_and') and selected)
              or (ins.op in ('or', 'logical_or') and not selected)):
            pending.extend((arg, selected) for arg in ins.args)
        elif ins.op in ('lt', 'le', 'gt', 'ge', 'eq', 'ne') and len(ins.args) == 2:
            left, right = ins.args
            a, b = local.get(left), local.get(right)
            if (a is None or b is None or
                    any(getattr(v, 'dtype', None) not in ('i32', 'i64') for v in (left, right))):
                continue
            op = ins.op if selected else dict(lt='ge', le='gt', gt='le', ge='lt',
                                              eq='ne', ne='eq')[ins.op]
            if op in ('gt', 'ge'):
                left, right, a, b = right, left, b, a
                op = 'lt' if op == 'gt' else 'le'
            if op in ('lt', 'le'):
                offset = int(op == 'lt')
                narrowed = ((a[0], min(a[1], b[1]-offset)),
                            (max(b[0], a[0]+offset), b[1]))
            elif op == 'eq':
                common = (max(a[0], b[0]), min(a[1], b[1]))
                narrowed = (common, common)
            else:
                continue
            for operand, span in zip((left, right), narrowed):
                # Contradictory arms remain conservatively counted; an empty
                # interval is not a valid scalar fact for the ordinary walker.
                if span[0] <= span[1] and _fit(span, operand.dtype) == span:
                    local[operand] = span
    return local


def _add(into, extra):
    for name, count in extra.items():
        into[name] = into.get(name, Count()).add(count)


def _alternative(left, right):
    result = {}
    for name in left.keys() | right.keys():
        a, b = left.get(name, Count()), right.get(name, Count())
        result[name] = Count(min(a.lower,b.lower), None if a.upper is None or b.upper is None else max(a.upper,b.upper))
    return result



def _count_keys(ins, count_key):
    key = ins.op if count_key is None else count_key(ins)
    if key is None:
        return ()
    keys = key if type(key) is tuple else (key,)
    if any(type(k) is not str for k in keys) or len(set(keys)) != len(keys):
        raise ValueError('invalid operation classifications')
    return keys


def count_operations(block, *, strides=None, scalar_inputs=None, max_nodes=20000,
                     _partition_loops=True, _partition_extents=False, count_key=None,
                     _correlated_loops=True, _workspace=None):
    """Return per-op execution bounds, or unknown for unsupported structure.

    Scalar input bounds are trusted metadata supplied by the launch planner,
    such as its own immutable program coordinates. They must never describe
    sampled or assumed tensor values. Tail predicates still count vector
    operations even when some lanes are inactive.
    Internal consumers may supply a count_key(instruction) classification;
    None skips that instruction's count without skipping its control flow.
    A tuple of distinct names counts simultaneous projections independently,
    preserving alternative-branch bounds for the primary operation.
    """
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError('work analysis requires a positive node budget')
    strides, inputs = dict(strides or {}), dict(scalar_inputs or {})
    for index, pair in inputs.items():
        if (type(index) is not int or index < 0 or type(pair) is not tuple or len(pair) != 2
                or _fit(pair, 'i64') != pair):
            raise ValueError('invalid scalar metadata bounds')
    remaining = [max_nodes]
    scan_remaining, partitions = [max_nodes],[0]
    sum_remaining, correlated = [max_nodes],[0]
    split_allowance = None
    memory = None
    if _workspace is not None:
        from .work_memory import MemoryFacts
        memory = MemoryFacts(*_workspace, budget=[max_nodes])
        # Whole-loop shortcuts do not model memory versions. Keep the ordinary
        # bounded traversal when private scalar metadata is being propagated.
        _partition_loops = _correlated_loops = False

    def visit(instructions, outer, depth=0, parent_definitions=None, outer_memory=None):
        nonlocal split_allowance
        if depth > 64: raise ValueError('region nesting budget')
        known, counts = dict(outer), {}
        definitions = dict(parent_definitions or {})
        memory = None if outer_memory is None else outer_memory.copy()
        for ins in instructions:
            remaining[0] -= 1
            if remaining[0] < 0: raise ValueError('instruction analysis budget')
            keys = _count_keys(ins, count_key)
            for key in keys:
                _add(counts, {key: Count(1,1)})
            if ins.op in ('for','reduce','reduce_group'):
                partial=None
                if _correlated_loops and sum_remaining[0]>0:
                    from .work_sums import correlated_loop
                    exact,scanned=correlated_loop(ins,known,budget=sum_remaining[0],count_key=count_key)
                    sum_remaining[0]-=scanned
                    if exact is not None:
                        # The invocation was already counted above. Nested
                        # invocations and their correlated bodies are summed.
                        for key in keys:
                            if exact.get(key) is not None:exact[key]-=1
                        correlated[0]+=1
                        if all(n is not None for n in exact.values()):
                            _add(counts,{name:Count(n,n) for name,n in exact.items() if n})
                            for value in (*ins.attrs.get('results',()),ins.result):
                                if value is not None:known[value]=None
                            continue
                        partial={name:n for name,n in exact.items() if n is not None}
                if ins.attrs.get('start',0) != 0 or ins.attrs.get('step',1) != 1:
                    raise ValueError('unsupported noncanonical loop bounds')
                extent = ins.attrs.get('extent')
                bound = (extent,extent) if type(extent) is int else known.get(extent)
                low, high = (0,None) if bound is None else (max(0,bound[0]),max(0,bound[1]))
                loop_counts={}
                if high != 0:
                    local = dict(known)
                    if 'iv' in ins.attrs:
                        local[ins.attrs['iv']] = None if high is None else (0,high-1)
                    for value in (*ins.attrs.get('accs',()), ins.attrs.get('acc')):
                        if value is not None: local[value] = None
                    loop_memory = None if memory is None else memory.copy()
                    if loop_memory is not None and high != 1:
                        loop_memory.before_loop(ins.body,local,definitions,
                            lambda instruction,facts,defs: _scalar(instruction,facts,defs,strides,inputs))
                    ranges = None
                    if (_partition_loops and split_allowance != 0 and low == high
                            and high > 1 and scan_remaining[0] > 0):
                        from .work_partitions import partition_loop, refinement_allowance
                        proposed,scanned = partition_loop(ins,local,high,budget=scan_remaining[0],
                            include_extents=_partition_extents)
                        scan_remaining[0] -= scanned
                        if len(proposed) > 1:
                            if split_allowance is None:
                                split_allowance = refinement_allowance(block, max_nodes)
                            # A successful scan visited every instruction in the body.
                            # Charge only the duplicate traversals; nested splits pay
                            # separately each time they are reached.
                            extra = (len(proposed) - 1) * scanned
                            if extra <= split_allowance:
                                split_allowance -= extra
                                ranges = proposed
                    if ranges is None:
                        nested, _, after_memory = visit(ins.body,local,depth+1,definitions,loop_memory)
                        _add(loop_counts,{name:count.scale(low,high) for name,count in nested.items()})
                        if memory is not None:
                            memory = after_memory if low else memory.join(after_memory)
                    else:
                        partitions[0] += len(ranges)-1
                        for start,stop in ranges:
                            local[ins.attrs['iv']] = start,stop-1
                            nested, _, _ = visit(ins.body,local,depth+1,definitions)
                            _add(loop_counts,{name:count.scale(stop-start,stop-start) for name,count in nested.items()})
                if partial is not None:
                    for name,n in partial.items():
                        previous=loop_counts.get(name,Count())
                        if not previous.lower<=n or previous.upper is not None and n>previous.upper:
                            raise ValueError('partial correlation contradicts interval bound')
                        loop_counts[name]=Count(n,n)
                _add(counts,loop_counts)
                for value in (*ins.attrs.get('results',()), ins.result):
                    if value is not None: known[value] = None
            elif ins.op in ('if','if_value','if_values'):
                condition = known.get(ins.args[0]) if ins.args else None
                predicate = ins.args[0] if ins.args else None
                split = ins.attrs.get('then_count') if ins.op == 'if_values' else len(ins.body)
                if type(split) is not int or not 0 <= split <= len(ins.body):
                    raise ValueError('malformed branch')
                if condition == (1,1):
                    nested, then, after_memory = visit(ins.body[:split],
                        _branch_facts(predicate, True, known, definitions),depth+1,definitions,memory)
                    otherwise = {}
                elif condition == (0,0):
                    nested, otherwise, after_memory = visit(ins.body[split:],
                        _branch_facts(predicate, False, known, definitions),depth+1,definitions,memory)
                    then = {}
                else:
                    left, then, left_memory = visit(ins.body[:split],
                        _branch_facts(predicate, True, known, definitions),depth+1,definitions,memory)
                    right, otherwise, right_memory = visit(ins.body[split:],
                        _branch_facts(predicate, False, known, definitions),depth+1,definitions,memory)
                    nested = _alternative(left,right)
                    after_memory = None if memory is None else left_memory.join(right_memory)
                memory = after_memory
                _add(counts,nested)
                results = ins.attrs.get('results',()) if ins.op == 'if_values' else ((ins.result,) if ins.result else ())
                n = len(results)
                if n and len(ins.args) != 1+2*n: raise ValueError('malformed branch values')
                for index,value in enumerate(results):
                    left, right = then.get(ins.args[1+index]), otherwise.get(ins.args[1+n+index])
                    known[value] = (left if condition == (1,1) else right if condition == (0,0) else _join(left,right))
            elif ins.op in ('arm_stream','arm_tile','vector_phase'):
                nested, _, memory = visit(ins.body,known,depth+1,definitions,memory)
                _add(counts,nested)
            elif ins.body or ins.op == 'while':
                raise ValueError('unsupported control flow: '+ins.op)
            else:
                fact = None if memory is None else memory.load(ins,known)
                if memory is not None:
                    memory.observe(ins,known)
                if ins.result is not None:
                    known[ins.result] = (fact if fact is not None else
                                        _scalar(ins,known,definitions,strides,inputs))
                    definitions[ins.result] = ins
        return counts, known, memory

    try:
        counts, _, _ = visit(block,{},outer_memory=memory)
    except ValueError as error:
        return dict(status='unknown', reason=str(error), operations=None)
    operations = {name:dict(lower=value.lower,upper=value.upper) for name,value in sorted(counts.items())}
    return dict(status='bounded' if any(c.lower != c.upper for c in counts.values()) else 'exact',
                operations=operations, visited_nodes=max_nodes-remaining[0],
                partition_scan_nodes=max_nodes-scan_remaining[0],interval_splits=partitions[0],
                correlated_scan_nodes=max_nodes-sum_remaining[0],correlated_loops=correlated[0])


def program_work(program, *, grid=(), invocations=1, iteration_extent=None, coordinate_domain=None, count_key=None,
                 coordinate_repetitions=1):
    """Count full setup+body work for immutable launch-coordinate ranges."""
    if type(invocations) is not int or invocations < 0:
        raise ValueError('invocation count must be nonnegative')
    if type(coordinate_repetitions) is not int or coordinate_repetitions < 1:
        raise ValueError('coordinate repetitions must be a positive integer')
    if any(type(n) is not int or n < 0 for n in grid):
        raise ValueError('grid dimensions must be nonnegative integers')
    if iteration_extent is not None and (type(iteration_extent) is not int or iteration_extent < 0):
        raise ValueError('shared iteration extent must be a nonnegative integer')
    from math import prod
    if coordinate_domain is None and iteration_extent is None and invocations==prod(grid)*coordinate_repetitions:
        coordinate_domain={f'_aks_grid_id_{axis}':n for axis,n in enumerate(grid)}
    if coordinate_domain is not None:
        coordinate_domain=dict(coordinate_domain)
        if (any(type(n) is not int or n<0 or type(name) is not str or
                (name!='_aks_shared_iteration' and
                 not (name.startswith('_aks_grid_id_') and name.rsplit('_',1)[1].isdigit()))
                for name,n in coordinate_domain.items()) or
                prod(coordinate_domain.values())*coordinate_repetitions!=invocations):
            raise ValueError('invalid complete coordinate domain')
    inputs = {}
    for index, node in enumerate(program.kernel.inputs):
        name = node.attr('name')
        if name == '_aks_shared_iteration' and iteration_extent:
            inputs[index] = 0, iteration_extent-1
        elif name.startswith('_aks_grid_id_'):
            axis = int(name.rsplit('_',1)[1])
            if axis < len(grid) and grid[axis] > 0:
                inputs[index] = 0,grid[axis]-1
    result = count_operations((*program.setup,*program.body),scalar_inputs=inputs,
                              _partition_extents=True,count_key=count_key)
    if invocations == 0:
        result = dict(status='exact', operations={}, visited_nodes=0)
    elif result['operations'] is not None:
        result['operations'] = {name:dict(lower=value['lower']*invocations,
            upper=None if value['upper'] is None else value['upper']*invocations)
            for name,value in result['operations'].items()}
    if invocations and coordinate_domain:
        from .work_grid import sum_coordinate_work
        summed=sum_coordinate_work(program,coordinate_domain,invocations=invocations//coordinate_repetitions,
                                   scalar_inputs=inputs,count_key=count_key)
        if summed is not None:
            if coordinate_repetitions != 1:
                summed=dict(summed,operations={name:dict(lower=value['lower']*coordinate_repetitions,
                    upper=None if value['upper'] is None else value['upper']*coordinate_repetitions)
                    for name,value in summed['operations'].items()},repetitions=coordinate_repetitions)
            if result['operations'] is None:
                result=summed
            else:
                tightened={}
                for name in result['operations'].keys() | summed['operations'].keys():
                    a=result['operations'].get(name,dict(lower=0,upper=0))
                    b=summed['operations'].get(name,dict(lower=0,upper=0))
                    lower=max(a['lower'],b['lower'])
                    finite=[n for n in (a['upper'],b['upper']) if n is not None]
                    upper=min(finite) if finite else None
                    if upper is not None and lower>upper:
                        raise ValueError('coordinate work contradicts invocation bounds')
                    if upper!=0:tightened[name]=dict(lower=lower,upper=upper)
                result=dict(result,operations=tightened,
                    status='bounded' if any(v['lower']!=v['upper'] for v in tightened.values()) else 'exact',
                    coordinate_sum=dict((k,v) for k,v in summed.items() if k!='operations'))
    return dict(result,invocations=invocations,scope='lowered-ir-execution-counts',
                machine_instruction_counts=False,performance_predicted=False,successful_invocations_only=True)


def _emission_program(program, backend, *, role=None):
    """Use the same preparation boundary for full and bounded inspection."""
    if backend not in ('c','llvm'):
        raise ValueError('work inspection requires a C or LLVM backend')
    if role is not None:
        from .preparation_lowering import PreparationStage, preparation_emitter
        emitter,program=preparation_emitter(PreparationStage(role,0,None,program),backend)
    elif program.schedule.matrix_engine in ('sme','sve'):
        from .arm_codegen import ArmCEmitter, ArmLLVMEmitter, VectorCEmitter, VectorLLVMEmitter
        matrix=program.schedule.matrix_engine=='sme'
        cls=(ArmCEmitter if matrix else VectorCEmitter) if backend=='c' else (ArmLLVMEmitter if matrix else VectorLLVMEmitter)
        emitter=cls()
    else:
        emitter=None
    if hasattr(emitter,'prepare_program'):
        program=emitter.prepare_program(program)
    return program


def emission_work(program, backend, *, role=None, grid=(), invocations=1, iteration_extent=None, coordinate_domain=None,
                  coordinate_repetitions=1):
    """Count emitted IR, including preparation, without predicting latency."""
    program=_emission_program(program,backend,role=role)
    return _prepared_emission_work(program,backend,role=role,grid=grid,invocations=invocations,
        iteration_extent=iteration_extent,coordinate_domain=coordinate_domain,coordinate_repetitions=coordinate_repetitions)


def _prepared_emission_work(program, backend, *, role=None, grid=(), invocations=1,
                            iteration_extent=None, coordinate_domain=None, coordinate_repetitions=1):
    from .preparation_work import operation_keys, separate
    from .typed_execution_work import operation_keys as typed_keys, separate as separate_typed
    from .access_pattern_work import operation_keys as access_keys, separate as separate_access
    result=program_work(program,grid=grid,invocations=invocations,iteration_extent=iteration_extent,
        coordinate_domain=coordinate_domain,coordinate_repetitions=coordinate_repetitions,
        count_key=lambda ins: access_keys(ins, typed_keys(ins, operation_keys(ins,standalone=role=='prepare'))))
    result=separate(separate_typed(separate_access(result)))
    from .emission_pressure import program_pressure
    from .lowering_decisions import report as selection_report
    return dict(result,frontier='emission-ir-v1',backend=backend,
                lowering_selection=selection_report(program),
                register_pressure=program_pressure(program),
                scope='emission-ir-execution-counts')


def _grid_programs(compiler, graph, schedule, composition, shared, target, backend, grid, *, emission=False):
    """Enumerate all numerical stages and their immutable launch domains."""
    if emission and backend not in ('c', 'llvm'):
        raise ValueError('work inspection requires a C or LLVM backend')
    from math import prod
    from .compilation_reuse import arm_program, arm_emission_program
    from .lowering import lower
    stages = []
    if shared is not None:
        partitions = shared.domain_partition[1] if getattr(shared,'domain_partition',()) else 1
        for read,program in zip(shared.reads,shared.preparations):
            domain=None
            if hasattr(read,'axes'):
                domain={f'_aks_grid_id_{axis}':grid[axis] for axis in read.axes}
                if read.iteration:domain['_aks_shared_iteration']=read.grid[-1]
            if emission:
                program = _emission_program(program, backend, role='prepare')
            stages.append(('prepare',program,prod(read.grid)*partitions,read.grid[-1] if read.iteration else None,domain))
        compute = (_emission_program(shared.computation, backend, role='compute')
                   if emission else shared.computation)
        stages.append(('compute',compute,prod(grid),None,None))
    else:
        inputs = ((stage.kernel,stage.schedule) for stage in composition.stages) if composition is not None else ((graph,schedule),)
        for kernel,selected in inputs:
            if selected.matrix_engine in ('sve','sme'):
                program = (arm_emission_program(compiler,kernel,backend,selected,target)
                           if emission else arm_program(compiler,kernel,backend,selected,target))
            else:
                program = lower(kernel,selected)
            stages.append(('compute',program,prod(grid),None,None))
    return stages


def grid_work(compiler, graph, schedule, composition, shared, target, backend, grid, *, emission=False):
    """Count all numerical stages of the selected grid, including preparation."""
    stages=_grid_programs(compiler,graph,schedule,composition,shared,target,backend,grid,emission=emission)
    partitions=shared.domain_partition[1] if getattr(shared,'domain_partition',()) else 1
    reports = [dict(role=role,stage=index,**(_prepared_emission_work(program,backend,
                   role=role if shared is not None else None,grid=grid,invocations=invocations,
                   iteration_extent=iteration_extent,coordinate_domain=domain,
                   coordinate_repetitions=partitions if role=='prepare' else 1)
                   if emission else program_work(program,grid=grid,invocations=invocations,
                       iteration_extent=iteration_extent,coordinate_domain=domain,
                       coordinate_repetitions=partitions if role=='prepare' else 1)))
               for index,(role,program,invocations,iteration_extent,domain) in enumerate(stages)]
    if emission:
        from .candidate_storage import access_windows
        storage_programs = _grid_programs(compiler, graph, schedule, composition,
                                          shared, target, backend, grid, emission=False)
        for report, (_, program, _, _, _) in zip(reports, storage_programs):
            report['storage_access'] = access_windows(program)
    totals = {}
    if any(row['operations'] is None for row in reports):
        status, operations = 'unknown', None
    else:
        for row in reports:
            _add(totals,{name:Count(value['lower'],value['upper']) for name,value in row['operations'].items()})
        status = 'bounded' if any(value.lower != value.upper for value in totals.values()) else 'exact'
        operations = {name:dict(lower=value.lower,upper=value.upper) for name,value in sorted(totals.items())}
    from .emission_pressure import grid_pressure
    from .preparation_work import aggregate as preparation_aggregate
    from .typed_execution_work import aggregate as typed_aggregate
    from .access_pattern_work import aggregate as access_aggregate
    return dict(status=status,operations=operations,stages=reports,
                **(dict(access_patterns=access_aggregate(reports)) if emission else {}),
                **(dict(typed_execution=typed_aggregate(reports)) if emission else {}),
                **(dict(operand_preparation=preparation_aggregate(reports)) if emission else {}),
                **(dict(register_pressure=grid_pressure(reports)) if emission else {}),
                scope='complete-grid-emission-ir' if emission else 'complete-grid-lowered-ir',
                **(dict(frontier='emission-ir-v1',backend=backend) if emission else {}),
                machine_instruction_counts=False,performance_predicted=False,successful_invocations_only=True)
