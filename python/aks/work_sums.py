"""Exact bounded polynomial work sums for correlated canonical loops.

Integer scalar expressions must be affine and fit their declared type over
the complete enclosing domain. Counts use rational polynomial coefficients,
but a completed sum must be a nonnegative integer. Unsupported or ambiguous
control retains the caller's interval analysis, never a sampled estimate.
"""
from fractions import Fraction
from math import comb


def _constant(value):
    # Most scalar forms and work counts stay integral. Introduce rational
    # coefficients only when polynomial summation actually requires them.
    coefficient = value if type(value) is int else Fraction(value)
    if isinstance(coefficient, Fraction) and coefficient.denominator == 1:
        coefficient = coefficient.numerator
    return {} if not coefficient else {(): coefficient}


def _check(poly):
    result = {m:c for m,c in poly.items() if c}
    if len(result)>64 or any(sum(p for _,p in m)>6 for m in result):
        raise ValueError('polynomial work budget')
    return result


def _add(a,b):
    result=dict(a)
    for m,c in b.items():result[m]=result.get(m,0)+c
    return _check(result)


def _scale(a,b):
    return _check({m:c*b for m,c in a.items()})


def _mul(a,b):
    result={}
    for left,x in a.items():
        for right,y in b.items():
            powers=dict(left)
            for v,p in right:powers[v]=powers.get(v,0)+p
            key=tuple(sorted(powers.items()))
            result[key]=result.get(key,0)+x*y
    return _check(result)


def _power(poly,n):
    result=_constant(1)
    for _ in range(n):result=_mul(result,poly)
    return result


def _scalar_constant(poly):
    return poly.get((),0) if not any(m for m in poly) else None


def _bounds(poly,domains):
    lower=upper=0
    for monomial,c in poly.items():
        lo=hi=1
        for variable,power in monomial:
            a,b=domains[variable]
            if a<0:raise ValueError('negative induction domain')
            lo*=a**power;hi*=b**power
        lower+=c*(lo if c>=0 else hi)
        upper+=c*(hi if c>=0 else lo)
    return lower,upper


def _sum_variable(poly,variable,extent):
    # S_p(n) = sum(i**p, i=0..n-1), from telescoping (i+1)**(p+1).
    # This expands bounded polynomial degree, never the runtime trip count.
    maximum=max((dict(m).get(variable,0) for m in poly),default=0)
    sums=[extent]
    for p in range(1,maximum+1):
        result=_power(extent,p+1)
        for j in range(p):result=_add(result,_scale(sums[j],-comb(p+1,j)))
        sums.append(_scale(result,Fraction(1,p+1)))
    result={}
    for monomial,c in poly.items():
        power=dict(monomial).get(variable,0)
        rest=tuple((v,p) for v,p in monomial if v!=variable)
        result=_add(result,_mul({rest:c},sums[power]))
    return result


def _nested_variable_extent(loop, budget):
    """A symbolic sum needs a nested trip count that can depend on an outer IV."""
    pending = [loop.body]
    scanned = 0
    while pending:
        region = pending.pop()
        for ins in region:
            if scanned == budget:
                return True, scanned  # Inconclusive: let the bounded symbolic walk decide.
            scanned += 1
            if ins.op in ('for', 'reduce', 'reduce_group') and type(ins.attrs.get('extent')) is not int:
                return True, scanned
            if ins.body:
                pending.append(ins.body)
    return False, scanned


def correlated_loop(instruction,known,*,budget,count_key=None):
    """Return per-operation exact counts when a nested bound is correlated.

    None entries retain interval bounds for branch-dependent operations.

    The loop invocation itself is included. Unknown extents and wrapping
    arithmetic decline. Ambiguous branches keep only equal operation counts
    and identical scalar results; other operation counts remain unresolved.
    The scan is globally charged by the caller even when it declines.
    """
    possible, scanned = _nested_variable_extent(instruction, budget)
    if not possible:
        return None, scanned
    from .lowered_work import _fit, _count_keys
    visited=[0];variable=[0];correlated=[False]
    split_allowance = None
    forms={v:_constant(pair[0]) for v,pair in known.items()
           if pair is not None and pair[0]==pair[1]}

    def checked(poly,dtype,domains):
        if poly is None:return None
        lo,hi=_bounds(poly,domains)
        if lo.denominator!=1 or hi.denominator!=1:return None
        if _fit((int(lo),int(hi)),dtype) is None:return None
        return _constant(lo) if lo==hi else poly

    def scalar(ins,env,domains):
        dtype=getattr(ins.result,'dtype',None)
        if dtype not in ('bool','i32','i64'):return None
        args=[env.get(v) for v in ins.args];poly=None
        if ins.op=='constant' and '_workspace_base' not in ins.attrs:
            value=ins.attrs.get('value')
            if type(value) in (int,bool):poly=_constant(int(value))
        elif ins.op=='cast' and len(args)==1:poly=args[0]
        elif len(args)==2 and all(p is not None for p in args):
            a,b=args;ca,cb=map(_scalar_constant,args)
            if ins.op=='add':poly=_add(a,b)
            elif ins.op=='sub':poly=_add(a,_scale(b,-1))
            elif ins.op=='mul' and (ca is not None or cb is not None):
                poly=_scale(b,ca) if ca is not None else _scale(a,cb)
            elif ins.op in ('idiv','trunc_div','rem') and cb is not None and cb>0 and _bounds(a,domains)[0]>=0:
                # An affine multiple plus a fixed remainder is exactly affine.
                if all(c.denominator==1 and (not m or c%cb==0) for m,c in a.items()):
                    poly=(_constant(a.get((),0)%cb) if ins.op=='rem' else
                          {m:c//cb for m,c in a.items()})
            elif ins.op in ('minimum','maximum','lt','le','gt','ge','eq','ne'):
                lo,hi=_bounds(_add(a,_scale(b,-1)),domains)
                if ins.op in ('minimum','maximum'):
                    if hi<=0:poly=a if ins.op=='minimum' else b
                    elif lo>=0:poly=b if ins.op=='minimum' else a
                else:
                    truth={'lt':(hi<0,lo>=0),'le':(hi<=0,lo>0),
                           'gt':(lo>0,hi<=0),'ge':(lo>=0,hi<0),
                           'eq':(lo==hi==0,hi<0 or lo>0),
                           'ne':(hi<0 or lo>0,lo==hi==0)}[ins.op]
                    if any(truth):poly=_constant(int(truth[0]))
        elif ins.op=='select' and len(args)==3 and args[0] is not None:
            flag=_scalar_constant(args[0])
            if flag in (0,1):poly=args[1] if flag else args[2]
        return checked(poly,dtype,domains)

    def walk(block,env,domains,depth=0):
        nonlocal split_allowance
        if depth>32:raise ValueError('correlated nesting budget')
        env=dict(env);counts={}
        fixed_counts = {}
        def add_count(key,poly):
            if key is not None:
                previous=counts.get(key,{})
                counts[key]=None if previous is None or poly is None else _add(previous,poly)
        for ins in block:
            if visited[0]>=budget:raise ValueError('correlated scan budget')
            visited[0]+=1
            for key in _count_keys(ins, count_key):
                fixed_counts[key] = fixed_counts.get(key, 0) + 1
            if ins.op in ('for','reduce','reduce_group'):
                if ins.attrs.get('start',0)!=0 or ins.attrs.get('step',1)!=1:
                    raise ValueError('noncanonical correlated loop')
                n=ins.attrs.get('extent')
                extent=_constant(n) if type(n) is int else env.get(n)
                if extent is None:raise ValueError('unknown correlated extent')
                lo,hi=_bounds(extent,domains)
                if hi<=0:
                    for v in (*ins.attrs.get('results',()),ins.result):
                        if v is not None:env[v]=None
                    continue
                if lo<0 or lo.denominator!=1 or hi.denominator!=1:
                    raise ValueError('unresolved clamped extent')
                iv=ins.attrs.get('iv')
                if iv is None or _fit((0,int(hi)-1),iv.dtype) is None:
                    raise ValueError('invalid induction range')
                correlated[0]|=any(m for m in extent)
                variable[0]+=1;axis=variable[0]
                # Fixed guard boundaries may separate first-iteration setup
                # from a correlated steady-state extent. Only use cuts reached
                # by every enclosing iteration; the final endpoint stays symbolic.
                cuts = [0]
                if hi > 1 and split_allowance != 0:
                    from .work_partitions import partition_loop, refinement_allowance
                    if split_allowance is None:
                        split_allowance = refinement_allowance((instruction,), budget)
                    if split_allowance:
                        facts = {v: tuple(map(int, _bounds(p, domains)))
                                 for v, p in env.items() if p is not None}
                        ranges, scanned = partition_loop(ins, facts, int(hi),
                            budget=split_allowance, include_extents=True)
                        visited[0] += scanned
                        split_allowance -= scanned
                        for _, stop in ranges[:-1]:
                            if stop > lo or split_allowance < scanned:
                                break
                            cuts.append(stop)
                            split_allowance -= scanned
                for index,start in enumerate(cuts):
                    end=_constant(cuts[index+1]) if index+1<len(cuts) else extent
                    end_hi=int(_bounds(end,domains)[1])
                    if end_hi<=start:continue
                    local=dict(env)
                    local[iv]=(_constant(start) if end_hi==start+1 else {((axis,1),):Fraction(1)})
                    for v in (*ins.attrs.get('accs',()),ins.attrs.get('acc')):
                        if v is not None:local[v]=None
                    nested,_=walk(ins.body,local,{**domains,axis:(start,end_hi-1)},depth+1)
                    for name,poly in nested.items():
                        summed=None if poly is None else _sum_variable(poly,axis,end)
                        if start and summed is not None:
                            summed=_add(summed,_scale(_sum_variable(poly,axis,_constant(start)),-1))
                        add_count(name,summed)
                for v in (*ins.attrs.get('results',()),ins.result):
                    if v is not None:env[v]=None
            elif ins.op in ('if','if_value','if_values'):
                condition=env.get(ins.args[0]) if ins.args else None
                flag=None if condition is None else _scalar_constant(condition)
                split=ins.attrs.get('then_count') if ins.op=='if_values' else len(ins.body)
                if type(split) is not int or not 0<=split<=len(ins.body):
                    raise ValueError('malformed correlated branch')
                results=ins.attrs.get('results',()) if ins.op=='if_values' else ((ins.result,) if ins.result else ())
                if results and len(ins.args)!=1+2*len(results):raise ValueError('malformed correlated branch')
                if flag in (0,1):
                    nested,local=walk(ins.body[:split] if flag else ins.body[split:],env,domains,depth+1)
                    for name,poly in nested.items():add_count(name,poly)
                    for i,v in enumerate(results):env[v]=local.get(ins.args[1+i+(0 if flag else len(results))])
                else:
                    left,yes=walk(ins.body[:split],env,domains,depth+1)
                    right,no=walk(ins.body[split:],env,domains,depth+1)
                    for name in left.keys()|right.keys():
                        a,b=left.get(name,{}),right.get(name,{})
                        add_count(name,a if a==b else None)
                    for i,v in enumerate(results):
                        a=yes.get(ins.args[1+i]);b=no.get(ins.args[1+i+len(results)])
                        env[v]=a if a==b else None
            elif ins.op in ('arm_stream','arm_tile','vector_phase'):
                nested,_=walk(ins.body,env,domains,depth+1)
                for name,poly in nested.items():add_count(name,poly)
            elif ins.body or ins.op=='while':raise ValueError('unsupported correlated control')
            elif ins.result is not None:env[ins.result]=scalar(ins,env,domains)
        # Direct instructions execute once per visit to this region. Only
        # nested control needs polynomial addition while traversing the block.
        for key, total in fixed_counts.items():
            add_count(key, _constant(total))
        return counts,env

    try:
        counts,_=walk((instruction,),forms,{})
        if not correlated[0]:return None,visited[0]
        result={}
        for name,poly in counts.items():
            if poly is None:
                result[name]=None
                continue
            value=_scalar_constant(poly)
            if value is None or value.denominator!=1 or value<0:
                raise ValueError('unresolved correlated count')
            if value:result[name]=int(value)
        return result,visited[0]
    except (ValueError,KeyError,OverflowError):
        return None,visited[0]
