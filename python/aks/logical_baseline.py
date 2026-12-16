"""Previously validated default retained as the uncalibrated reference choice."""
from fractions import Fraction
import math
from .logical_tiles import rank

def select(entry,bound,specs,automatic, *, traces=None, source_profiles=None):
    from .frontend import FrontendError
    from .grid_context import grid_scope
    from .logical_tile_plans import inspect_resources
    from .source_tile_work import _UnsupportedSourceWork,source_cost,work_score
    fn=entry.function;context=fn.resources
    lanes=max(1,context.target.sme_bits//32)
    fixed={n:bound.arguments[n] for n in specs if n not in automatic}
    shapes={n:v.shape for n,v in bound.arguments.items() if hasattr(v,'shape')}
    ranked=rank(specs,shapes,lanes=lanes,workers=context.workers,
                cache_bytes=context.cache_bytes,fixed=fixed)
    names=tuple(specs)
    options={n:sorted({r['tiles'][n] for r in ranked}) for n in names}
    records={};observed=[];declined=set();precisions={}
    profile_limit=64
    errors=(ValueError,TypeError,NotImplementedError,FrontendError)
    def profile(tiles):
        key=tuple(tiles[n] for n in names)
        if key in records:return records[key]
        if len(records)>=profile_limit:return None
        records[key]=None
        selected=bound.signature.bind(*bound.args,**bound.kwargs)
        selected.arguments.update(tiles)
        try:
            arguments,_,schema=fn._bind_artifact(selected.args,selected.kwargs)
            grid=entry._resolve(schema)
            observed.append((tuple(tiles.items()),grid))
            with grid_scope(grid):traced=fn._trace_bound(arguments)
            if traces is not None:
                traces[tuple(sorted(tiles.items()))] = arguments, grid, traced
            try:work=source_cost(traced[0],grid)
            except _UnsupportedSourceWork:
                declined.add(key)
                return None
            if source_profiles is not None:
                source_profiles[tuple(sorted(tiles.items()))] = work
            # Preserve the established two-axis FP32 policy. Half grids may
            # also expose just the independent output axis.
            if traced[1]!=('none',()) or len(work['matrices'])!=1:
                declined.add(key)
                return None
            dtype=work['matrices'][0].get('dtype','f32')
            precisions[key]=dtype
            if len(specs)==1 and dtype=='f32':
                declined.add(key)
                return None
            tasks=math.prod(grid)
            if not tasks:
                declined.add(key)
                return None
            waves=(tasks+context.workers-1)//context.workers
            group=1 if dtype=='f32' else 2
            padded=sum(math.ceil(m['shape'][0]/lanes)*lanes*
                       math.ceil(m['shape'][1]/lanes)*lanes*
                       math.ceil(m['shape'][2]/group)*group*m['invocations']
                       for m in work['matrices'])
            total=work_score(work,lanes)+(4//group)*(padded-work['counts']['matrix_fmas'])
            score=(Fraction(total*waves,tasks) if dtype=='f32' else
                   Fraction(total,min(tasks,context.workers)))
        except errors:return None
        row=(score,key,dict(tiles),arguments,grid,traced)
        records[key]=row
        return row
    current=profile(ranked[0]['tiles'])
    if current is None:
        # Only a completed trace can prove this anchor is outside the policy.
        # Binding/tracing failures and later resource failures remain retryable.
        anchor=tuple(ranked[0]['tiles'][n] for n in names)
        return None,observed if anchor in declined else ()
    for axis in (*names,*names):
        choices=[profile(current[2]|{axis:width}) for width in options[axis]]
        valid=[r for r in choices if r is not None]
        if valid:current=min(valid,key=lambda r:r[:2])
    ordered=sorted((r for r in records.values() if r is not None),key=lambda r:r[:2])
    anchor_key=tuple(ranked[0]['tiles'][n] for n in names)
    if precisions.get(anchor_key) in ('f16','bf16'):
        from .logical_half_selection import select
        alternatives=[]
        reductions=[n for n in automatic if specs[n].kind=='reduction']
        parallel=[n for n in names if specs[n].kind=='parallel']
        if reductions and parallel:
            reduction,=reductions
            rows,=parallel
            spec=specs[reduction]
            extent=shapes[spec.tensor][spec.axis]
            if extent>max(options[reduction]):
                widths=tuple(dict.fromkeys((extent,(extent+2*lanes-1)//(2*lanes)*(2*lanes))))
                proposals=[ranked[0]['tiles']|{reduction:k,rows:q}
                           for k in widths for q in options[rows][:2]]
                profile_limit+=len(proposals)
                alternatives=[row for tiles in proposals if (row:=profile(tiles)) is not None]
        tiles,complete=select(fn,ordered,records.get(anchor_key),alternatives=alternatives)
        return tiles,observed if complete and all(r is not None for r in records.values()) else ()
    for _,_,tiles,arguments,grid,traced in ordered[:8]:
        try:plan=inspect_resources(fn,arguments,grid,_traced=traced)
        except errors:continue
        if plan['active_worker_workspace_bytes']<=context.cache_bytes*3//4:
            # Unknown traces are not cached: their grid-dependent behavior
            # has not been fully observed for this specialization.
            return tiles,observed if all(r is not None for r in records.values()) else ()
    return None,()

