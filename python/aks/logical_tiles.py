"""Metadata-only logical tiles, independent of operator names and shape tables."""
from dataclasses import dataclass
from itertools import product
from functools import lru_cache
import math


from .resources import ExecutionResources as TileResources


def planning_resources(function, *, workers=None, allow_host_queries=True):
    """Use the execution budget for occupancy, never invented CPU identities.

    Offline compilation may know the worker count without owning any threads.
    Its cache estimate remains conservative unless compilation targets the host.
    """
    from .target import Target
    from .block_resources import worker_cache_bytes
    import os
    explicit = getattr(function, 'resources', None)
    if explicit is not None:
        if workers is not None and workers != explicit.workers:
            raise ValueError('logical tile worker budget differs from execution resources')
        return explicit
    pool = getattr(function, 'pool', None)
    explicit_target = getattr(function, 'target', None)
    if not allow_host_queries and explicit_target is None and pool is None:
        raise ValueError('offline logical tile planning requires an explicit target')
    target = explicit_target or (pool.target if pool else Target.host())
    cpus = tuple(pool.cpus) if pool else (
        tuple(sorted(os.sched_getaffinity(0)))
        if allow_host_queries and explicit_target is None and hasattr(os, 'sched_getaffinity') else ())
    if workers is None:
        workers = max(1, len(cpus))
    if type(workers) is not int or not 1 <= workers < 2**31:
        raise ValueError('logical tile worker budget must be a positive INT32 integer')
    if pool is not None and workers != len(pool.cpus):
        raise ValueError('logical tile worker budget differs from the supplied pool')
    cache = worker_cache_bytes(tuple(sorted(cpus))) if cpus and allow_host_queries else None
    from .performance_profile import host_profiles
    profiles = host_profiles(target) if cpus and allow_host_queries else ()
    return TileResources(target, workers, cache, profiles)


@dataclass(frozen=True)
class Tile:
    """An optional source parameter whose integer value is compiler selected.

    ``tensor`` names an array parameter; ``axis`` identifies its tiled extent.
    Parallel tiles partition independent output work. Reduction tiles change
    source loop blocking, so the author must permit that numerical variation.
    Explicit positive integers always override automatic selection.
    """
    tensor: str
    axis: int
    kind: str = 'parallel'

    def __post_init__(self):
        if (type(self.tensor) is not str or not self.tensor or type(self.axis) is not int
                or self.axis < 0 or self.kind not in ('parallel', 'reduction')):
            raise ValueError('Tile requires an array name, nonnegative axis and parallel/reduction kind')


def candidates(extent, lanes):
    """Bound code geometry, include aligned divisors, never enumerate elements."""
    grain = 2 * lanes
    ceiling = min(max(grain, ((extent + grain - 1)//grain)*grain), 32*lanes)
    values = set(range(grain, ceiling + 1, grain))
    for parts in range(1, 17):
        width = ((extent + parts*grain - 1)//(parts*grain))*grain
        if grain <= width <= ceiling: values.add(width)
    return tuple(sorted(values))


def rank(specs, shapes, *, lanes, workers, cache_bytes, fixed=None, itemsize=4):
    """Rank a bounded joint space by tails, traffic, cache and worker occupancy.

    The estimate models one two-axis matrix working set. It is deliberately
    conservative and is not a predicted latency. The supported combinations contain
    at most one parallel axis and one reduction axis.
    """
    fixed = fixed or {}
    if not specs or len(specs) > 2 or len({s.kind for s in specs.values()}) != len(specs):
        raise ValueError('automatic tiles support one parallel and one reduction axis')
    rows = []
    for name, spec in specs.items():
        shape = shapes.get(spec.tensor)
        if shape is None or spec.axis >= len(shape) or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError('Tile must reference a concrete array axis')
        rows.append((name, spec, shape))
    widths = [(fixed[name],) if name in fixed else candidates(shape[s.axis], lanes)
              for name,s,shape in rows]
    # Wide column-bank lowering needs complete panels in both axes. With a
    # ragged two-axis domain, use the narrow family instead of predicting a
    # wide fast path whose proof cannot hold. Explicit dimensions still win.
    ragged = len(rows)==2 and any(shape[s.axis] % (2*lanes) for _,s,shape in rows)
    if ragged:
        widths = [(2*lanes,) if s.kind=='parallel' and name not in fixed else options
                  for (name,s,_),options in zip(rows,widths)]
    reports = []
    for values in product(*widths):
        dims = {s.kind: (shape[s.axis], width) for (_,s,shape),width in zip(rows,values)}
        m,q = dims.get('parallel', (1,1)); n,k = dims.get('reduction', (1,1))
        feature = max(math.prod(shape[s.axis+1:]) for _,s,shape in rows)
        batches = max((math.prod(shape[:s.axis]) for _,s,shape in rows if s.kind=='parallel'), default=1)
        mq,nk = max(1,(m+q-1)//q),max(1,(n+k-1)//k)
        # Keep the complete reusable input domain when it occupies at most
        # half of private cache. Otherwise charge active operand panels only.
        # Counting just a panel in the resident case lets private scratch
        # evict the very packed inputs that justify reuse across programs.
        scalar_bytes = max(4,itemsize)
        private_bytes = scalar_bytes*(q*k + 3*q*feature)
        domain_bytes = scalar_bytes*2*((n+2*lanes-1)//(2*lanes))*(2*lanes)*feature
        resident = len(rows)==2 and domain_bytes <= cache_bytes//2
        input_bytes = scalar_bytes*2*(nk*k if resident else k)*feature
        footprint = private_bytes + input_bytes
        padded = mq*q*nk*k
        traffic = mq*nk*(q*k + (2*q+2*k)*feature)
        work = padded*feature/lanes + traffic
        work *= max(1, workers/max(1,batches*mq))
        fits = footprint <= cache_bytes*3//4
        # First avoid cache overflow, then minimize padded arithmetic/traffic.
        # At equal padded/traffic work, fewer independent programs amortize
        # per-program setup and calls. Residency already gates eligibility;
        # smaller scratch alone does not establish faster execution.
        tasks = batches*mq
        score = (not fits, 0 if fits else footprint, work, tasks, footprint, q, k)
        reports.append(dict(score=score, tiles=dict(zip(specs,values)),
            padded_elements=padded, traffic_elements=traffic,
            working_set_bytes=footprint, cache_fit=fits, compute_tasks=tasks,
            reduction_blocks=nk, estimated_work=work,
            cache_mode='resident-domain' if resident else 'streamed-panels',
            private_bytes=private_bytes, input_residency_bytes=input_bytes))
    return sorted(reports, key=lambda r:r['score'])


def choose(specs, shapes, **options):
    return rank(specs, shapes, **options)[0]['tiles']


def bind_specialization(function, args, kwargs, schema):
    """Reuse the compiled geometry for omitted Tile parameters.

    A compiled handle owns its source specialization, even when a later plan
    selects other tiles. Explicit user integers still go through normal binding
    and schema validation. Deployment already freezes these defaults in its
    signature; ordinary Python handles must obey the same contract.
    """
    parameters = function.definition.signature.parameters
    specs = {name: p.default for name, p in parameters.items() if isinstance(p.default, Tile)}
    if not specs:
        return function._bind(args, kwargs, trace=False)
    bound = function.definition.signature.bind(*args, **kwargs)
    selected = dict(schema)
    for name, descriptor in specs.items():
        value = bound.arguments.get(name, descriptor)
        if isinstance(value, Tile) and value == descriptor:
            entry = selected.get(name)
            if (not entry or len(entry) != 2 or entry[0] != 'int'
                    or type(entry[1]) is not int or entry[1] < 1):
                raise ValueError('compiled specialization requires a positive logical tile size')
            bound.arguments[name] = entry[1]
    from .jit import _DEFAULT_BIND
    if (getattr(function._bind, '__func__', None) is _DEFAULT_BIND
            and bound.signature is function.definition.signature):
        return function._bind(args, kwargs, trace=False, _bound=bound)
    return function._bind(bound.args, bound.kwargs, trace=False)


def bind_execution_domain(function):
    """Freeze one allowed NUMA domain before planning a live parallel kernel."""
    from .jit import _DEFAULT_BIND, _DEFAULT_TRACE, _DEFAULT_COMPILE
    if (getattr(function._bind, '__func__', None) is not _DEFAULT_BIND
            or getattr(function._trace_bound, '__func__', None) is not _DEFAULT_TRACE
            or getattr(function._compile_bound, '__func__', None) is not _DEFAULT_COMPILE):
        return
    if function.resources is not None or function.schedule is not None:
        return
    if function.policy is not None and function.policy.reuse != 'auto':
        return
    pool = function.pool
    # Target-only functions may describe a different machine. A supplied pool
    # identifies an actual execution domain without changing offline behavior.
    if function.target is not None and (pool is None or function._owned_pool):
        return
    context = getattr(function, '_logical_tile_context', None)
    if pool is None:
        from .resources import host_domain
        context, cpus = host_domain()
        function._execution_cpus = cpus
    elif context is None:
        context = planning_resources(function)
    if pool is not None and (context.target != pool.target or context.workers != len(pool.cpus)):
        return
    if function.target is not None and context.target != function.target:
        return
    function._logical_tile_context = context
    function.resources = context
    function.target = context.target


def resolve(function, bound):
    specs = {name:p.default for name,p in bound.signature.parameters.items() if isinstance(p.default,Tile)}
    if not specs: return
    fixed = {}
    for name in specs:
        value = bound.arguments[name]
        if isinstance(value,Tile):
            if value != specs[name]: raise ValueError('Tile override must be a positive integer')
        elif type(value) is not int or value < 1:
            raise ValueError('logical tile sizes must be positive integers')
        else: fixed[name]=value
    if len(fixed)==len(specs): return
    shapes = {name:tuple(value.shape) for name,value in bound.arguments.items() if hasattr(value,'shape')}
    explicit = getattr(function, 'resources', None)
    pool = getattr(function, 'pool', None)
    schedule = getattr(function, 'schedule', None)
    workers = (explicit.workers if explicit is not None else len(pool.cpus) if pool is not None
               else schedule.threads if schedule is not None else 1)
    context = getattr(function,'_logical_tile_context',None)
    if context is None or context.workers != workers:
        # Freeze the planning context before a lazy pool is created. Preparing
        # that specialization must not select different source parameters.
        # Ungridded calls without an execution budget remain single-worker.
        context = function._logical_tile_context = planning_resources(function, workers=workers)
    target, workers, cache = context.target, context.workers, context.cache_bytes
    import numpy as np
    from .jit import _is_torch_tensor
    from .types import DType
    itemsize = max(value.element_size() if _is_torch_tensor(value)
                   else (value.dtype.itemsize if isinstance(value.dtype, DType) else np.dtype(value.dtype).itemsize)
                   for name,value in bound.arguments.items() if name in shapes)
    sizes = _cached_choose(tuple(specs.items()), tuple(sorted(shapes.items())),
        max(1,(target.sme_bits or target.sve_bits or 128)//(8*max(4,itemsize))), workers,
        cache or (256<<10), tuple(sorted(fixed.items())), itemsize)
    bound.arguments.update(sizes)


@lru_cache(maxsize=256)
def _cached_choose(specs, shapes, lanes, workers, cache_bytes, fixed, itemsize):
    return tuple(choose(dict(specs),dict(shapes),lanes=lanes,workers=workers,
                        cache_bytes=cache_bytes,fixed=dict(fixed),itemsize=itemsize).items())
