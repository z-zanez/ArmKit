"""Bounded interval partitions for loop-guard work accounting, not unrolling."""


def refinement_allowance(block, limit):
    """Reserve enough visits for one traversal of every syntactic instruction."""
    if not isinstance(block, (list, tuple)):
        return 0
    pending = [block]
    while pending:
        region = pending.pop()
        limit -= len(region)
        if limit <= 0:
            return 0
        pending.extend(ins.body for ins in region if ins.body)
    return limit


def partition_loop(instruction, known, extent, *, budget, max_cuts=3, include_extents=False):
    """Split at affine predicate boundaries, preserving the complete domain.

    Only exact trip counts and nonoverflowing scalar affine expressions are
    used. Arbitrarily choosing fewer boundaries remains conservative because
    the caller analyzes every interval. A bounded scan failure keeps one range.
    """
    iv = instruction.attrs.get('iv')
    if iv is None or type(extent) is not int or extent < 2 or not max_cuts:
        return ((0,extent),),0
    from .lowered_work import _fit
    forms = {value:(0,pair[0]) for value,pair in known.items()
             if pair is not None and pair[0] == pair[1] and getattr(value,'dtype',None) in ('i32','i64')}
    forms[iv] = 1,0
    points, visited = set(),[0]
    affine_ops = {'cast', 'add', 'sub', 'mul', 'minimum', 'maximum',
                  'lt', 'le', 'gt', 'ge', 'eq', 'ne'}

    def fit(form, dtype):
        if form is None: return None
        a,b = form
        bounds = sorted((b,a*(extent-1)+b))
        return form if _fit(tuple(bounds),dtype) is not None else None

    def walk(block, available, predicates, bounds, depth=0):
        if depth > 64: raise ValueError('partition nesting budget')
        available,predicates,bounds = dict(available),dict(predicates),dict(bounds)
        for ins in block:
            if visited[0] >= budget: raise ValueError('partition scan budget')
            visited[0] += 1
            if ins.op in ('if','if_value','if_values') and ins.args:
                points.update(predicates.get(ins.args[0],()))
            if include_extents and ins.op in ('for', 'reduce', 'reduce_group'):
                points.update(bounds.get(ins.attrs.get('extent'), ()))
            if ins.body:
                walk(ins.body,available,predicates,bounds,depth+1)
            if ins.result is None or ins.body: continue
            # Vector arithmetic cannot create affine scalar facts. Keep absent
            # facts absent instead of copying thousands of None/empty entries
            # into every nested region; still propagate nonempty cut ancestry.
            args = ([available.get(value) for value in ins.args]
                    if ins.op in affine_ops else ())
            form = None
            cuts = set()
            if bounds:
                for value in ins.args:
                    cuts.update(bounds.get(value, ()))
            if ins.op == 'constant' and '_workspace_base' not in ins.attrs and type(ins.attrs.get('value')) is int:
                form = 0,ins.attrs['value']
            elif ins.op == 'cast' and len(args) == 1:
                form = args[0]
            elif len(args) == 2 and all(a is not None for a in args):
                (a,b),(c,d) = args
                if ins.op == 'add': form = a+c,b+d
                elif ins.op == 'sub': form = a-c,b-d
                elif ins.op == 'mul' and (not a or not c): form = a*d+b*c,b*d
                elif ins.op in ('minimum', 'maximum') and ins.result.dtype in ('i32', 'i64'):
                    coefficient, offset = a-c, b-d
                    if coefficient:
                        crossing = (-offset)//coefficient
                        cuts.update(p for p in (crossing, crossing+1) if 0 < p < extent)
                elif ins.op in ('lt','le','gt','ge','eq','ne'):
                    coefficient,offset = a-c,b-d
                    if coefficient:
                        crossing = (-offset)//coefficient
                        marked = {p for p in (crossing,crossing+1) if 0 < p < extent}
                        if marked:
                            predicates[ins.result] = marked
                        else:
                            predicates.pop(ins.result, None)
            if ins.op in ('logical_not','and','or','logical_and','logical_or','logical_xor'):
                marked = set()
                if predicates:
                    for value in ins.args:
                        marked.update(predicates.get(value, ()))
                if marked:
                    predicates[ins.result] = marked
                else:
                    predicates.pop(ins.result, None)
            if ins.op == 'select' and len(ins.args) == 3:
                cuts.update(predicates.get(ins.args[0], ()))
            if cuts:
                bounds[ins.result] = cuts
            else:
                bounds.pop(ins.result, None)
            form = fit(form, getattr(ins.result, 'dtype', None))
            if form is not None:
                available[ins.result] = form
            else:
                available.pop(ins.result, None)

    try:
        walk(instruction.body,forms,{},{})
    except ValueError:
        return ((0,extent),),visited[0]
    cuts = [0,*sorted(points)[:max_cuts],extent]
    return tuple(zip(cuts,cuts[1:])),visited[0]
