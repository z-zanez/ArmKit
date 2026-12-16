"""Proven affine row aggregation for independent multi-matrix grid programs."""

from .access import input_accesses
from .partition import POINTWISE
from .control_flow import loop_key, loop_region, for_loop
from .grid_memory import prove_grid_shape
from .ir import Kernel, _rebuild, arange
from .source_memory import is_reference


class Ineligible(ValueError):
    pass


def aggregate(kernel, grid, width):
    if width < 2 or not grid or grid[0] <= 0 or len(kernel.outputs) != 1:
        raise Ineligible('invalid grid aggregation')
    tail = grid[0] % width != 0
    if any(a.read and a.write for a in input_accesses(kernel)):
        raise Ineligible('read/write alias')
    loops = {loop_key(n): n for n in kernel.nodes if n.op == 'loop_result'}
    if len(loops) != 1:
        raise Ineligible('requires one loop')
    leader = next(iter(loops.values()))
    body = loop_region(leader)
    nodes = (*kernel.nodes, *body.nodes)
    if any(n.op.startswith('atomic_') or (n.op.startswith('memory_') and n.op not in {
            'memory_read', 'memory_write', 'memory_token', 'memory_anchor'})
            or n.op in {'assertion', 'while_result', 'conditional_result'} for n in nodes):
        raise Ineligible('unsupported effects')
    if any(n.op in {'memory_write', 'loop_result'} for n in body.nodes):
        raise Ineligible('nested loop or body write')
    coordinate = next((n for n in kernel.inputs if n.attr('name') == '_aks_grid_id_0'), None)
    if coordinate is None:
        raise Ineligible('missing grid coordinate')
    count = leader.attr('state_count')
    bindings = {n.attr('name'): n for n in body.inputs}
    captures = {bindings[f'capture_{i}']: n for i, n in enumerate(leader.args[count+1:])
                if f'capture_{i}' in bindings}

    def unwrap(n):
        while n.op == 'after' or n in captures:
            n = n.args[1] if n.op == 'after' else captures[n]
        return n

    seeds = {}
    for n in nodes:
        if n.op != 'add':
            continue
        for offset, local in (n.args, n.args[::-1]):
            offset = unwrap(offset)
            if offset.op != 'mul':
                continue
            a, b = map(unwrap, offset.args)
            if b is coordinate:
                a, b = b, a
            if a is not coordinate or b.op != 'constant':
                continue
            rows = b.attr('value')
            base = local
            while base.op in {'reshape', 'broadcast_to'}:
                base = base.args[0]
            axes = [i for i, d in enumerate(local.shape) if d != 1]
            if (base.op == 'arange' and base.attr('start') == 0 and base.attr('step') == 1
                    and base.attr('stop') == rows and len(axes) == 1
                    and local.shape[axes[0]] == rows and rows > 1):
                seeds[n] = (axes[0], rows)
    if not seeds or len({r for _, r in seeds.values()}) != 1:
        raise Ineligible('no common contiguous affine rows')
    if any(n in body.nodes for n in seeds):
        raise Ineligible('row address must be an outer capture')

    # Every lane-dependent scalar must terminate in a recognized address vector.
    seen = set()
    def independent(n):
        if n in seen or n in seeds:
            return
        seen.add(n)
        if n is coordinate:
            raise Ineligible('grid-dependent scalar outside affine rows')
        if n.op == 'loop_result':
            independent(n.args[0])
            for x in n.args[1:count+1]: independent(x)
            for x in body.outputs: independent(x)
        elif n in captures:
            independent(captures[n])
        else:
            for x in n.args: independent(x)
    for out in kernel.outputs: independent(out)

    axes = {n: a for n, (a, _) in seeds.items()}
    edges = []
    forbidden = set()
    def link(a, ai, b, bi):
        if a.shape[ai] != b.shape[bi]:
            raise Ineligible('inconsistent row extent')
        if a.shape[ai] > 1:
            edges.append(((a, ai), (b, bi)))
    def broadcast(a, b):
        for ai, d in enumerate(a.shape):
            bi = ai + len(b.shape) - len(a.shape)
            if bi >= 0 and d == b.shape[bi] and d > 1:
                link(a, ai, b, bi)
    pointwise = POINTWISE - {'after', 'broadcast_to'}
    for n in nodes:
        if n in seeds:
            continue
        if n.op in pointwise:
            for a in n.args: broadcast(a, n)
        elif n.op == 'after':
            broadcast(n.args[1], n)
        elif n.op == 'broadcast_to':
            broadcast(n.args[0], n)
        elif n.op == 'reshape':
            a = n.args[0]
            ia = [i for i,d in enumerate(a.shape) if d != 1]
            ib = [i for i,d in enumerate(n.shape) if d != 1]
            if [a.shape[i] for i in ia] != [n.shape[i] for i in ib]:
                forbidden.update((x,i) for x in (a,n) for i in range(len(x.shape)))
            else:
                for ai,bi in zip(ia,ib): link(a,ai,n,bi)
        elif n.op == 'transpose':
            for bi,ai in enumerate(n.attr('axes')): link(n.args[0],ai,n,bi)
        elif n.op in {'sum','max','min'}:
            a, reduced = n.args[0], n.attr('axis')
            forbidden.add((a,reduced))
            for ai in range(len(a.shape)):
                if ai != reduced:
                    link(a,ai,n,ai if n.attr('keepdims') or ai < reduced else ai-1)
        elif n.op == 'matmul':
            a,b = n.args
            link(a,0,n,0)
            forbidden.update(((a,1),(b,0),(b,1),(n,1)))
        elif n.op == 'memory_read':
            for a in n.args[2:]: broadcast(a,n)
        elif n.op == 'memory_write':
            operands = n.args[2:]
            shape = max(operands,key=lambda x:len(x.shape))
            for a in operands: broadcast(a,shape)
        elif n.op == 'axis_extent':
            forbidden.add((n.args[0],n.attr('axis')))
        elif n.op in {'loop_result','input','buffer_input','memory_token','memory_anchor',
                      'constant','constant_table','arange'}:
            pass
        else:
            forbidden.update((x,i) for x in (n,*n.args) if not is_reference(x)
                             for i in range(len(x.shape)))
    for i, out in enumerate(body.outputs):
        state = bindings.get(f'state_{i}')
        initial = leader.args[1+i]
        if state is not None: broadcast(state,out)
        broadcast(initial,out)
        for n in kernel.nodes:
            if n.op == 'loop_result' and n.attr('output_index') == i: broadcast(n,out)
    for a,b in captures.items():
        if not is_reference(a): broadcast(a,b)
    changed = True
    while changed:
        changed = False
        for (a,ai),(b,bi) in edges:
            for x,xi,y,yi in ((a,ai,b,bi),(b,bi,a,ai)):
                if axes.get(x) == xi:
                    if y in axes and axes[y] != yi: raise Ineligible('two varying axes')
                    if y not in axes: axes[y]=yi; changed=True
    if any(axes.get(n) == a for n,a in forbidden):
        raise Ineligible('row reduction or unsupported row operation')
    if tail and any(n.op in {'floor_div','modulo'} and n in axes
                    and (n.args[1].op != 'constant' or not n.args[1].attr('value')) for n in nodes):
        raise Ineligible('padded rows may execute a failing integer division')
    if not any(n.op == 'matmul' and n in axes for n in body.nodes):
        raise Ineligible('no widened matrix computation')
    # Reject pre-loop writes, including token-only dependencies.
    pending, visited = list(leader.args), set()
    while pending:
        n=pending.pop()
        if n in visited: continue
        visited.add(n)
        if n.op=='memory_write': raise Ineligible('pre-loop write')
        pending.extend(n.args)
    prove_grid_shape(kernel,grid)
    outer = {n:n for n in kernel.inputs}
    outer['_tail_coordinate'] = coordinate
    for n in kernel.inputs:
        if n in axes:
            from .segmented import primitive
            axis=axes[n]
            outer[n]=primitive('take',n,arange(n.shape[axis]*width)%n.shape[axis],axis)
    def shape(n):
        dims=list(n.shape)
        if n in axes: dims[axes[n]] *= width
        return tuple(dims)
    def rewrite(n,mapping):
        if n in mapping: return mapping[n]
        if n in seeds:
            axis,rows=seeds[n]
            dims=[1]*len(n.shape); dims[axis]=rows*width
            value=(coordinate*(rows*width)+arange(rows*width).reshape(dims))
            # Preserve control/error dependencies hidden by affine matching.
            from .assertions import after
            pending=list(n.args)
            visited=set()
            while pending:
                dep=pending.pop()
                if dep in visited: continue
                visited.add(dep)
                if dep.op=='after':
                    value=after(rewrite(dep.args[0],mapping),value)
                    pending.append(dep.args[1])
                else:
                    pending.extend(dep.args)
        elif n.op=='loop_result':
            initial=tuple(rewrite(x,mapping) for x in leader.args[1:count+1])
            caps=tuple(rewrite(x,mapping) for x in leader.args[count+1:])
            if tail:
                caps=(*caps,mapping['_tail_coordinate'])
            def run(iteration,*params):
                names={'iteration':iteration}
                names.update((f'state_{i}',x) for i,x in enumerate(params[:count]))
                names.update((f'capture_{i}',x) for i,x in enumerate(params[count:]))
                local={x:names[x.attr('name')] for x in body.inputs}
                if tail:
                    local['_tail_coordinate']=params[-1]
                return tuple(rewrite(x,local) for x in body.outputs)
            results=for_loop(rewrite(leader.args[0],mapping),initial,run,captures=caps)
            for x in kernel.nodes:
                if x.op=='loop_result': mapping[x]=results[x.attr('output_index')]
            return mapping[n]
        else:
            args=tuple(rewrite(a,mapping) for a in n.args)
            if tail and n.op in {'memory_read','memory_write'}:
                # Suppress padded logical programs even when the public buffer
                # extends beyond the requested grid. Real rows retain all masks.
                domain=max(n.args[2:],key=lambda x:len(x.shape))
                varying=next((a for a in n.args[2:] if a in axes),None)
                if varying is not None:
                    axis=axes[varying]+len(domain.shape)-len(varying.shape)
                    rows=next(iter(seeds.values()))[1]
                    dims=[1]*len(domain.shape); dims[axis]=rows*width
                    active=(mapping['_tail_coordinate']*(rows*width)
                            +arange(rows*width).reshape(dims)) < grid[0]*rows
                    args=(*args[:-2],args[-2]&active,args[-1])
            attrs=dict(n.attrs)
            if n.op in {'reshape','broadcast_to'}: attrs['shape']=shape(n)
            if n.op in {'input','buffer_input'}: attrs['shape']=n.shape
            value=_rebuild(n.op,args,attrs,n.dtype)
            if n in axes and value.shape != shape(n):
                # Invariant tables/local indices repeat once per logical program.
                if value.shape != n.shape: raise Ineligible('unexpected inferred shape')
                from .segmented import primitive
                axis=axes[n]
                value=primitive('take',value,arange(n.shape[axis]*width)%n.shape[axis],axis)
        mapping[n]=value
        if value.shape != shape(n): raise Ineligible('row shape propagation mismatch')
        return value
    combined=Kernel(kernel.name,tuple(rewrite(x,outer) for x in kernel.outputs),locations=kernel.locations)
    physical=((grid[0]+width-1)//width,*grid[1:])
    prove_grid_shape(combined,physical)
    return combined,physical,dict(width=width,rows=next(iter(seeds.values()))[1],seeds=len(seeds))



def select_rows(kernel, grid, *, workers, cache_bytes, inspect):
    """Aggregate matrix chains using static ownership, cache and wave budgets."""
    from .grid_grouping import candidate_widths, read_bytes
    from .block_resources import working_set_fits
    loops = {loop_key(n): n for n in kernel.nodes if n.op == 'loop_result'}
    if len(loops) != 1 or not cache_bytes:
        return None
    body = loop_region(next(iter(loops.values())))
    if sum(n.op == 'matmul' for n in body.nodes) < 2:
        return None
    for width in candidate_widths(grid, workers):
        try:
            graph, physical, _ = aggregate(kernel, grid, width)
            reads = read_bytes(graph)
            if reads is None:
                continue
            scratch = inspect(graph)
            if working_set_fits(scratch, reads, cache_bytes):
                return graph, physical
        except (ValueError, NotImplementedError):
            continue
    return None
