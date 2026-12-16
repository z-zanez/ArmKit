"""Static selection and per-source reuse of invocation-shared grid packing."""
from dataclasses import replace
import math
import os

from .block_resources import worker_cache_bytes
from .grid_budget import estimate_shared_grid
from .grid_shared_launch import CompiledSharedPacking, compile_shared_grid, supports_shared_runtime
from .grid_shared_packing import lower
from .resources import compilation_resources


def plan_shared_grid(kernel, schedule, target, grid, *, workers,
                     private_cache_bytes, workspace_limit, owner_local, diagnostics=None,
                     memory_estimate=None, planning_budget=None, _resident_products=False):
    """Choose the existing shared layout without host queries or native loads.

    Entries supply their complete-call memory estimator so rejection can
    continue to another layout. Callers still recheck actual runtime storage.
    This plan owns no tensor values or execution resources.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError('shared grid worker budget must be a positive integer')
    if type(workspace_limit) is not int or workspace_limit < 0:
        raise ValueError('shared grid workspace budget must be nonnegative')
    if (private_cache_bytes is None or private_cache_bytes <= 0
            or not math.prod(grid) or math.prod(grid) < 4 * workers):
        if diagnostics is not None:
            diagnostics.append(dict(attempt='eligibility',selected=False,
                reason='unknown private cache capacity' if not private_cache_bytes or private_cache_bytes<=0 else
                       'insufficient independent computation',workers=workers,compute_tasks=math.prod(grid)))
        return None
    from .shared_resident_lifetimes import select as select_lifetime
    from .grid_preparation_guards import attach
    def finish(plan):
        return attach(plan, kernel, schedule, target, grid)

    def assess(plan):
        decision = plan.selection(workers, private_cache_bytes=private_cache_bytes,
                                  workspace_limit=workspace_limit)
        if memory_estimate is not None:
            from dataclasses import asdict
            memory = memory_estimate(plan)
            decision['launch_memory'] = dict(asdict(memory), total_bytes=memory.total_bytes)
            reason = (planning_budget.rejection(memory,total_limit=workspace_limit) if planning_budget is not None else
                      'whole-launch memory budget' if memory.total_bytes > workspace_limit else None)
            if decision['selected'] and reason is not None:
                decision.update(selected=False, reason=reason)
        return decision

    def record(attempt, plan, error=None):
        if diagnostics is None: return
        if plan is None:
            diagnostics.append(dict(attempt=attempt,selected=False,
                reason='no eligible shared preparation' if error is None else str(error)))
        else:
            diagnostics.append(dict(attempt=attempt,domain_axes=list(plan.domain_axes),
                **assess(plan)))
    failure = None
    try:
        plan = lower(kernel, schedule, target, grid,
                     domain_workers=workers if owner_local else None,
                     _resident_products=_resident_products)
    except (ValueError, NotImplementedError) as error:
        failure = error
        plan = None
    record('owner-local' if owner_local else 'global',plan,failure)
    if (plan is not None and plan.domain_axes and assess(plan)['reason'] in
            ('workspace budget', 'whole-launch memory budget', 'caller workspace capacity')):
        # A smaller allocation is useful under a hard budget, but is not a
        # latency prediction. Preserve the qualified layout when it fits.
        failure = None
        try:
            compact = lower(kernel, schedule, target, grid, domain_workers=workers,
                            _transient_prefix=True, _resident_products=_resident_products)
        except (ValueError, NotImplementedError) as error:
            failure, compact = error, None
        record('owner-local-transient', compact, failure)
        if compact is not None and compact.transient_prefix and assess(compact)['selected']:
            return finish(select_lifetime(compact, target))
        failure = None
        try:
            exclusive = lower(kernel, schedule, target, grid, domain_workers=workers,
                              _resident_products=_resident_products, _exclusive_storage=True)
        except (ValueError, NotImplementedError) as error:
            failure, exclusive = error, None
        record('owner-local-exclusive', exclusive, failure)
        if exclusive is not None and exclusive.exclusive_storage and assess(exclusive)['selected']:
            return finish(select_lifetime(exclusive, target))

    if plan is None or (plan.domain_axes and not assess(plan)['selected']):
        # Rejecting an owner-local layout must not suppress the global path.
        failure = None
        try:
            plan = lower(kernel, schedule, target, grid, _resident_products=_resident_products)
        except (ValueError, NotImplementedError) as error:
            failure = error
            plan = None
        record('global-fallback',plan,failure)
    if plan is not None and assess(plan)['selected'] and (plan.domain_axes or not owner_local):
        return finish(select_lifetime(plan, target))
    if owner_local:
        from .grid_partitioned_owner import lower as partitioned
        failure = None
        try:
            candidate = partitioned(kernel, schedule, target, grid, workers=workers,
                                    assess=assess, resident_products=_resident_products)
        except (ValueError, NotImplementedError) as error:
            failure, candidate = error, None
        record('partitioned-owner', candidate, failure)
        if candidate is not None and assess(candidate)['selected']:
            return finish(select_lifetime(candidate, target))
    if plan is not None and assess(plan)['selected']:
        return finish(select_lifetime(plan, target))
    return None


def select_shared_grid(compiled, *, planning_budget=None):
    function, schedule = compiled.function, compiled.core.schedule
    policy = getattr(function, 'policy', None)
    if policy is not None and policy.reuse != 'auto':
        return compiled
    if (compiled._shared is not None or function.schedule is not None or schedule is None
            or schedule.matrix_engine != 'sme' or schedule.threads != 1
            or not math.prod(compiled.grid)):
        return compiled
    from .target import Target
    pool = function.pool
    resources = getattr(function, 'resources', None)
    target = resources.target if resources is not None else (function.target or (pool.target if pool is not None else Target.host()))
    if resources is None and not hasattr(os, 'sched_getaffinity'):
        return compiled
    available = tuple(pool.cpus) if pool is not None else (
        () if resources is not None else tuple(sorted(os.sched_getaffinity(0))))
    workers = resources.workers if resources is not None else (compiled._workers or (
        len(available) if pool is not None else min(math.prod(compiled.grid), len(available))))
    cpus = available[:workers]
    if not workers or math.prod(compiled.grid) < 4 * workers:
        return compiled
    if resources is None and target != Target.host(): return compiled
    if pool is not None and not supports_shared_runtime(pool._handle):
        return compiled
    cache_bytes = resources.cache_bytes if resources is not None else worker_cache_bytes(tuple(sorted(cpus)))
    if cache_bytes is None:
        return compiled
    # Match the existing source specialization caches: bounded, owned by the
    # JIT function, and containing code/plans only, never caller tensor data.
    cache = function._shared_grid_plans
    limit = (512 << 20) if compiled.max_internal_bytes is None else compiled.max_internal_bytes
    if planning_budget is not None:
        limit=min(limit,512 << 20)
    key = (compiled.core, compiled.grid, workers, cpus, cache_bytes, limit, compiled._resident_products,
           repr(target.to_dict()))
    if planning_budget is not None:
        key += (planning_budget,)
    if key in cache:
        cache.move_to_end(key)
        return compiled if cache[key] is None else replace(compiled, _shared=cache[key])
    # LoopPrograms capture resources when lowered, before stage compilation.
    with compilation_resources(function.resources):
        plan = plan_shared_grid(compiled.kernel, schedule, target, compiled.grid,
            workers=workers, private_cache_bytes=cache_bytes, workspace_limit=limit,
            owner_local=compiled.core.output_schema == ('none', ()),
            memory_estimate=lambda plan: estimate_shared_grid(compiled, plan), planning_budget=planning_budget,
            _resident_products=compiled._resident_products)
    selected = compiled
    if plan is not None:
        preview = replace(compiled, _shared=CompiledSharedPacking(plan, (), target))
        if (planning_budget.rejection(preview.memory_estimate,total_limit=limit) is None if planning_budget is not None
                else preview.memory_estimate.total_bytes <= limit):
            previous_pool = function.pool
            try:
                selected = compile_shared_grid(compiled, _plan=plan)
            except BaseException:
                if previous_pool is None and function._owned_pool:
                    function.pool.close()
                    function.pool, function._owned_pool = None, False
                raise
    cache[key] = selected._shared
    if len(cache) > 64:
        cache.popitem(last=False)
    return selected


def select_shared_artifact(artifact):
    """Use the normal planner for an unloaded grid with declared resources."""
    from .grid_budget import GridStorage, estimate_grid
    from .grid_shared_artifact import SharedPackingArtifact, compile_shared_artifact
    function, schedule = artifact.function, artifact.core.schedule
    resources = function.resources
    policy = function.policy
    if (resources is None or function.schedule is not None or schedule is None
            or schedule.matrix_engine != 'sme' or schedule.threads != 1
            or (policy is not None and policy.reuse != 'auto')):
        return artifact
    limit = 512 << 20
    with compilation_resources(resources):
        plan = plan_shared_grid(artifact.kernel, schedule, resources.target, artifact.grid,
            workers=resources.workers, private_cache_bytes=resources.cache_bytes,
            workspace_limit=limit, owner_local=artifact.core.output_schema == ('none', ()),
            memory_estimate=lambda plan: estimate_shared_grid(artifact, plan,
                storage=GridStorage(True, resources.workers, True)),
            _resident_products=artifact._resident_products)
    if plan is None:
        return artifact
    preview = replace(artifact, _shared=SharedPackingArtifact(plan, (), resources.target))
    if estimate_grid(preview, storage=GridStorage(True, resources.workers, True)).total_bytes > limit:
        return artifact
    shared = compile_shared_artifact(plan, function.compiler, artifact.core.backend, resources.target)
    return replace(artifact, _shared=shared)
