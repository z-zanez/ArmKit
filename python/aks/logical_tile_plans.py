"""Shared logical candidates inspected through the actual grid planners.

Resource evidence is separate from optional calibrated time predictions.
Inspection never runs a kernel and preserves the ordinary-entry anchor.
"""
from dataclasses import asdict
import math
from types import SimpleNamespace


def inspect_plan(function, bound, grid, *, storage=None, shared_runtime=True, planning_budget=None, _traced=None, program_grouping="auto"):
    return _inspect_plan(function, bound, grid, storage=storage, shared_runtime=shared_runtime,
        planning_budget=planning_budget, _traced=_traced, program_grouping=program_grouping,
        diagnostics=True)


def inspect_resources(function, bound, grid, *, storage=None, shared_runtime=True,
                      planning_budget=None, _traced=None, program_grouping="auto"):
    """Plan actual grid storage without constructing emitted-work diagnostics.

    This follows the same grouping, preparation and allocation decisions as
    complete inspection. It is not a source-size heuristic or a latency model.
    """
    return _inspect_plan(function, bound, grid, storage=storage, shared_runtime=shared_runtime,
        planning_budget=planning_budget, _traced=_traced, program_grouping=program_grouping,
        diagnostics=False)


def _inspect_execution(function, bound, grid, *, _traced=None):
    """Inspect bounded vector work and storage for ordinary tile selection."""
    from .vector_phases import work_reuse_scope
    with work_reuse_scope():
        return _inspect_plan(function,bound,grid,storage=None,shared_runtime=True,
            planning_budget=None,_traced=_traced,program_grouping="auto",
            diagnostics='execution')


def _inspect_plan(function, bound, grid, *, storage, shared_runtime, planning_budget,
                  _traced, program_grouping, diagnostics):
    from .compilation_reuse import compilation_scope
    from .compiler_pipeline import plan_source
    from .grid_budget import GridStorage, estimate_grid, estimate_shared_grid
    from .grid_context import grid_scope
    from .grid_grouping import plan_programs
    from .grid_shared_artifact import SharedPackingArtifact
    from .grid_shared_compile import plan_shared_grid
    from .grid_shared_launch import stage_sources
    from .lowered_work import grid_work

    resources, compiler = function.resources, function.compiler
    target, workers = resources.target, resources.workers
    policy, backend = function.policy, function.backend
    storage = GridStorage(True, workers, True) if storage is None else storage
    if not isinstance(storage,GridStorage) or storage.workers!=workers:
        raise ValueError('inspection storage differs from execution workers')
    automatic = function.schedule is None and (policy is None or policy.reuse == 'auto')
    if program_grouping not in ("auto", "original"):
        raise ValueError("unknown program grouping")
    if program_grouping == "original" and not automatic:
        raise ValueError("structural candidates require automatic scheduling")
    logical_grid = grid
    with grid_scope(grid), compilation_scope(compiler, max_entries=8, lowering=True,
                                             preparation=bool(diagnostics), resources=resources):
        graph, returns = function._trace_bound(bound) if _traced is None else _traced
        from .candidate_plan_reuse import key as plan_key
        cache = getattr(compiler, '_candidate_plans', None)
        cache_key = (None if cache is None else
                     plan_key(function, graph, returns, grid, storage, shared_runtime, planning_budget))
        if cache_key is not None and program_grouping != "auto":
            cache_key = (cache_key, program_grouping)
        if cache_key is not None and not diagnostics:
            cache_key = (cache_key, 'resources-v1')
        elif cache_key is not None and diagnostics == 'execution':
            cache_key = (cache_key, 'execution-v1')
        cached = None if cache is None else cache.get(cache_key)
        if cached is not None:
            return cached
        from .source_tile_work import source_cost, _UnsupportedSourceWork
        try:
            source_matrix_expressions = len(source_cost(graph, grid)['matrices'])
        except _UnsupportedSourceWork:
            source_matrix_expressions = None
        column_exports = False
        resident_products = False
        if automatic and returns == ('none', ()) and program_grouping == 'auto':
            graph, grid, column_exports, resident_products = plan_programs(graph, grid, compiler, target, backend,
                workers=workers, cache_bytes=resources.cache_bytes, policy=policy,
                planning_budget=planning_budget, storage=storage, shared_runtime=shared_runtime)
        schedule, composition = plan_source(graph, compiler, target, backend, function.schedule,
            task_grid=True, allow_host_queries=False, policy=policy, column_exports=column_exports,
            resources=resources)
        estimate = (composition.compilation_estimate if composition is not None else
                    compiler.inspect(graph, backend=backend, schedule=schedule, target=target))
        core = SimpleNamespace(workspace_bytes=estimate.workspace_bytes,
                               stage_count=len(composition.stages) if composition is not None else 1)
        preview = SimpleNamespace(core=core, kernel=graph, grid=grid, function=function,
                                  _workers=workers, _shared=None)
        shared = None
        limit = 512 << 20 if planning_budget is None else min(512 << 20,planning_budget.total_bytes)
        preparation_decisions = []
        if automatic and composition is None and schedule.matrix_engine == 'sme' and shared_runtime:
            shared = plan_shared_grid(graph, schedule, target, grid, workers=workers,
                private_cache_bytes=resources.cache_bytes, workspace_limit=limit,
                owner_local=returns == ('none', ()),diagnostics=preparation_decisions,
                memory_estimate=lambda plan: estimate_shared_grid(preview, plan, storage=storage),
                planning_budget=planning_budget, _resident_products=resident_products)
            if shared is not None:
                preview._shared = SharedPackingArtifact(shared, (), target)
                actual = estimate_grid(preview, storage=storage)
                if (planning_budget.rejection(actual,total_limit=limit) is not None if planning_budget is not None
                        else actual.total_bytes > limit):
                    preparation_decisions.append(dict(attempt='whole-launch-budget',selected=False,
                        reason='whole-launch storage exceeds workspace budget'))
                    preview._shared, shared = None, None
        memory = estimate_grid(preview, storage=storage)
        if planning_budget is not None and planning_budget.rejection(memory) is not None:
            raise ValueError(planning_budget.rejection(memory))
        from .grid_outputs import result_contract
        result = dict(logical_grid=list(logical_grid), physical_grid=list(grid),
            result_contract=result_contract(graph,grid,returns,composition is not None),
            graph_sha256=graph.digest, column_exports=column_exports,
            schedule=None if composition is not None else schedule.to_dict(),
            composition=composition is not None,
            preparation=(None if shared is None else
                dict(shared.resources(workers), domain_axes=list(shared.domain_axes))),
            preparation_decisions=preparation_decisions,
            memory=dict(asdict(memory), total_bytes=memory.total_bytes),
            compute_tasks=math.prod(grid), workers=workers,
            active_worker_workspace_bytes=(0 if not math.prod(grid) else
                shared.private_stride if shared is not None else ((estimate.workspace_bytes + 63) // 64 * 64)),
            private_cache_bytes=resources.cache_bytes)
        result['source_matrix_expressions'] = source_matrix_expressions
        if planning_budget is not None:
            result['planning_budget'] = planning_budget.to_dict()
        if program_grouping != 'auto':
            result['program_grouping'] = program_grouping
        if not diagnostics:
            if cache is not None: cache.remember(cache_key, result)
            return result
        if diagnostics == 'execution':
            from .execution_bounds import grid_execution_bounds
            result['lowered_work']=grid_execution_bounds(
                compiler,graph,schedule,composition,shared,target,backend,grid)
            if cache is not None: cache.remember(cache_key,result)
            return result
        if shared is not None:
            records = tuple(stage_sources(shared, compiler, backend, target))
            sources = dict((metadata['source_sha256'], len(text.encode()))
                           for _, text, metadata in records)
            source_bytes = sum(sources.values())
            source_hashes = tuple(sources)
        else:
            source_bytes, source_hashes = estimate.source_bytes, estimate.source_hashes
        result.update(
            work_classification='arm-lowered-v2',
            lowered_work=grid_work(compiler,graph,schedule,composition,shared,target,backend,grid,emission=True),
            numerical_source_bytes=source_bytes, numerical_source_hashes=list(source_hashes))
        from .execution_bounds import grid_execution_bounds
        result['candidate_work']=grid_execution_bounds(
            compiler,graph,schedule,composition,shared,target,backend,grid)
        if cache is not None:
            cache.remember(cache_key, result)
        return result


def inspect_candidates(grid_function, args, kwargs, *, limit=4, _storage=None, _shared_runtime=True,
                       _planning_budget=None):
    """Inspect up to eight feasible candidates in the normal tile ranking.

    Only TensorType metadata and an explicit execution-resource context are
    accepted. Each candidate uses its own logical grid before graph tracing;
    physical aggregation and packed storage then use the production planners.
    """
    with grid_function.function._borrow():
        return _inspect_candidates(grid_function, args, kwargs, limit=limit,
                                   storage=_storage,shared_runtime=_shared_runtime,
                                   planning_budget=_planning_budget)


def _inspect_candidates(grid_function, args, kwargs, *, limit, storage=None, shared_runtime=True,
                        planning_budget=None):
    from .logical_tiles import Tile, rank
    from .frontend import FrontendError
    from .types import TensorType
    function = grid_function.function
    if (function.resources is None or function.compiler is None or function.pool is not None):
        raise ValueError('tile inspection requires explicit resources/compiler and no live pool')
    if type(limit) is not int or not 1 <= limit <= 8:
        raise ValueError('tile inspection limit must be between one and eight')
    if function.schedule is not None and function.schedule.threads != 1:
        raise ValueError('grid programs use serial per-program schedules')
    bound = function.definition.signature.bind(*args, **kwargs)
    bound.apply_defaults()
    def metadata_only(value):
        if type(value) in (tuple, list):
            return all(metadata_only(child) for child in value)
        return not hasattr(value, 'shape') or isinstance(value, TensorType)
    if not all(metadata_only(value) for value in bound.arguments.values()):
        raise TypeError('tile inspection requires TensorType metadata')
    tensors = {name: value for name, value in bound.arguments.items() if hasattr(value, 'shape')}
    specs = {name: p.default for name, p in bound.signature.parameters.items() if isinstance(p.default, Tile)}
    fixed = {}
    for name, descriptor in specs.items():
        value = bound.arguments[name]
        if isinstance(value, Tile) and value == descriptor:
            continue
        if type(value) is not int or value < 1:
            raise ValueError('logical tile sizes must be positive integers')
        fixed[name] = value
    resources = function.resources
    itemsize = max((value.dtype.itemsize for value in tensors.values()), default=4)
    lanes = max(1, (resources.target.sme_bits or resources.target.sve_bits or 128) // (8 * max(4, itemsize)))
    from .logical_candidates import generate, POLICY
    all_ranked = generate(specs, tensors, fixed, resources)
    anchor = None
    if specs and len(fixed)<len(specs):
        _,_,default_schema=grid_function._bind_for_grid(bound.args,bound.kwargs,artifact=True)
        defaults={n:value[1] for n,value in default_schema if n in specs}
        ordinary_report=getattr(function,'_logical_cost_report',None)
        if ordinary_report is not None and ordinary_report.get('candidate_space'):
            by_tiles={tuple(r['tiles'].items()):r for r in all_ranked}
            all_ranked=[by_tiles.get(tuple(tiles.items())) or
                rank(specs,{n:value.shape for n,value in tensors.items()},lanes=lanes,
                     workers=resources.workers,cache_bytes=resources.cache_bytes or (256<<10),
                     fixed=tiles,itemsize=itemsize)[0]
                for tiles in ordinary_report.get('candidate_order',ordinary_report['candidate_space'])]
            anchor=dict(tiles=defaults,policy='ordinary-entry-v1')
        if defaults!=all_ranked[0]['tiles']:
            selected=next((row for row in all_ranked if row['tiles']==defaults),None)
            if selected is None:
                # Ordinary selection can admit full reductions beyond the bounded search.
                selected=rank(specs,{name:value.shape for name,value in tensors.items()},
                    lanes=lanes,workers=resources.workers,
                    cache_bytes=resources.cache_bytes or (256 << 10),
                    fixed=defaults,itemsize=itemsize)[0]
            all_ranked=[selected,*[row for row in all_ranked if row is not selected]]
            anchor=dict(tiles=defaults,policy='ordinary-entry-v1')
    ranked=all_ranked[:16]
    anchor_metadata={} if anchor is None else dict(default_anchor=anchor)
    order=list(range(len(ranked)))
    reports = []
    supported = 0
    for shape_rank in order:
        row=ranked[shape_rank]
        selected = bound.signature.bind(*bound.args, **bound.kwargs)
        selected.arguments.update(row['tiles'])
        try:
            traced, _, schema = function._bind_artifact(selected.args, selected.kwargs)
            grid=grid_function._resolve(schema)
            plan = inspect_plan(function, traced, grid,
                                storage=storage,shared_runtime=shared_runtime,planning_budget=planning_budget,
                                _traced=None)
        except (ValueError, NotImplementedError, FrontendError) as error:
            # Tracing preserves the source location while wrapping shape
            # validation. Syntax/name errors remain errors in the program.
            if isinstance(error,FrontendError) and not isinstance(error.__context__,(ValueError,NotImplementedError)):
                raise
            reports.append(dict(tiles=row['tiles'], status='unsupported', reason=str(error)))
        else:
            reports.append(dict(tiles=row['tiles'], status='inspected', heuristic=row, plan=plan))
            supported += 1
        reports[-1]['shape_rank']=shape_rank
        if supported >= limit:
            break
    from .logical_portfolio import costs
    from .candidate_cost import extract, estimate
    from .performance_profile import for_resources
    performance=for_resources(resources,function.backend,function.compiler)
    selected=[i for i,row in enumerate(reports) if row['status']=='inspected']
    for index,row in enumerate(reports):
        row['shape_rank']=index
        if row['status']=='inspected':
            row['graph_costs']=costs(row['plan'])
            if performance is not None:
                row['cost']=estimate(extract(row['plan']),performance).to_dict()
    # Preserve failures for diagnostic callers, while bounding the candidate
    # interface consumed by complete-grid tuning and benchmark entry points.
    failures=[i for i,row in enumerate(reports) if row['status']!='inspected']
    visible=selected+failures[:max(0,limit-len(selected))]
    return dict(candidates=[reports[i] for i in visible],
                **anchor_metadata,
                considered=reports,ranked_count=len(ranked),
                candidate_policy=POLICY,
                inspection_limit=16,compilation_performed=False,
                performance_predicted=performance is not None,selection_changed=False,
                **({} if performance is None else dict(cost_profile=performance.data)))
