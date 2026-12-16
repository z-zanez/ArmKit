"""Bounded graph-driven geometry shared with explicit logical-tile tuning."""
from collections import OrderedDict
from dataclasses import fields
import inspect
import json
from time import perf_counter

from .logical_tiles import Tile
from .block_policy import DEFAULT_POLICY
from .resources import ExecutionResources


def _schema_tiles(schema, tiles):
    return tuple((name, ('int', tiles[name]) if name in tiles else value)
                 for name,value in schema)


def _binding(bound, schema, tiles):
    from .jit import _DeferredBinding
    values=dict(bound.arguments);values.update(tiles)
    selected_schema=_schema_tiles(schema,tiles)
    if isinstance(bound,_DeferredBinding):
        return _DeferredBinding(bound.signature,values,selected_schema),selected_schema
    return inspect.BoundArguments(bound.signature,values),selected_schema


def _grids_match(entry, schema, observed):
    """Decode invariant metadata once while still checking every observed grid."""
    from types import MappingProxyType
    from .source_grid import GridFunction, _grid_metadata
    from .grid_context import validate_grid
    if type(entry) is not GridFunction:
        return all(entry._resolve(_schema_tiles(schema,dict(values)))==grid
                   for values,grid in observed)
    if not callable(entry.grid):
        return all(entry.grid==grid for _,grid in observed)
    metadata=dict(_grid_metadata(schema))
    for values,grid in observed:
        current=metadata.copy()
        current.update(values)
        if validate_grid(entry.grid(MappingProxyType(current)))!=grid:
            return False
    return True


def select_binding(entry, args, kwargs, bound, schema, *, build=None):
    """Select omitted Tile values without rereading/importing runtime arrays."""
    fn=entry.function
    if fn.resources is None or not fn.resources.cache_bytes:
        return bound,schema
    explicit = fn.definition.signature.parameters
    if all(not isinstance(p.default, Tile) or type(kwargs.get(n)) is int
           for n,p in explicit.items()):
        return bound,schema
    requested=fn.definition.signature.bind(*args,**kwargs);requested.apply_defaults()
    specs={n:p.default for n,p in requested.signature.parameters.items() if isinstance(p.default,Tile)}
    automatic=tuple(n for n,spec in specs.items() if requested.arguments[n]==spec)
    context=fn.resources
    from .jit import _DEFAULT_BIND, _DEFAULT_TRACE, _DEFAULT_COMPILE
    if (not automatic or len(specs) not in (1,2) or context is None or not context.cache_bytes
            or len(specs)==1 and next(iter(specs.values())).kind!='parallel'
            or not context.target.sme_bits
            or getattr(fn._bind,'__func__',None) is not _DEFAULT_BIND
            or getattr(fn._trace_bound,'__func__',None) is not _DEFAULT_TRACE
            or getattr(fn._compile_bound,'__func__',None) is not _DEFAULT_COMPILE
            or 'sme' not in context.target.features or fn.schedule is not None
            or fn.policy is not None and fn.policy.reuse!='auto'):
        return bound,schema
    from .source_dependencies import dependency_key
    from .runtime import Compiler
    if fn.compiler is None: fn.compiler=Compiler()
    dependency=dependency_key(fn.definition, compiler=fn.compiler)
    from .performance_profile import for_resources
    performance=for_resources(context, fn.backend, fn.compiler)
    key=None
    if dependency is not None and type(fn.compiler) is Compiler:
        grid_key=('callable',id(entry.grid)) if callable(entry.grid) else ('static',entry.grid)
        resource_key = context.to_dict()
        if type(context) is not ExecutionResources:
            for field in fields(context):
                if field.name not in ExecutionResources.__dataclass_fields__:
                    resource_key.setdefault(field.name, getattr(context, field.name))
        key=(schema,dependency,automatic,grid_key,json.dumps(dict(
            resources=resource_key,backend=fn.backend,
            performance=None if performance is None else performance.digest,
            policy=(fn.policy or DEFAULT_POLICY).to_dict(),
            toolchain=fn.compiler.identity,compiler=fn.compiler.toolchain.compiler,
            flags=fn.compiler.toolchain.flags),sort_keys=True))
    cache=getattr(fn,'_logical_choices',None)
    if cache is None: cache=fn._logical_choices=OrderedDict()
    previous=None if key is None else cache.get(key)
    if previous is not None:
        tiles,observed,report=previous
        # A callback can change source dependencies even with identical extents.
        if (_grids_match(entry,schema,observed) and
                (tiles is not None or dependency_key(fn.definition, compiler=fn.compiler)==dependency)):
            cache.move_to_end(key)
            fn._logical_cost_report=report
            if tiles is None:return bound,schema
            return _binding(bound,schema,dict(tiles))
        del cache[key]
    from .function_bundle import _value
    from .jit import JITFunction, _NUMPY_TYPES
    from .types import TensorType
    def decode(value):
        if value[0] in ('tensor','buffer'): return TensorType(tuple(value[2]),_NUMPY_TYPES[value[1]])
        if value[0] in ('tuple','list'):
            return (tuple if value[0]=='tuple' else list)(decode(v) for v in value[1])
        return _value(value)
    metadata=inspect.BoundArguments(requested.signature,{n:decode(v) for n,v in schema})
    for name in automatic: metadata.arguments[name]=specs[name]
    replay = None
    if build is not None and key is not None and performance is not None:
        from .compilation_reuse import grid_source_replay
        replay = build.enter_context(grid_source_replay(fn.compiler))
    with JITFunction(fn.definition,compiler=fn.compiler,resources=context,
                     backend=fn.backend,policy=fn.policy) as offline:
        grid_entry = offline[entry.grid]
        choice,observed=_search(grid_entry,metadata,specs,automatic)
        fn._logical_cost_report=getattr(offline,'_logical_cost_report',None)
        from .logical_stream_panel import narrower_intermediate
        from .frontend import FrontendError
        extra = []
        try:
            panel = narrower_intermediate(grid_entry, metadata, specs, automatic, choice, extra)
        except (ValueError, TypeError, NotImplementedError, FrontendError):
            # Preserve a legal original selection and retry incomplete traces.
            observed, panel = (), None
        if observed and extra:
            observed = [*observed, *extra]
        if panel is not None:
            previous = choice
            choice = panel['tiles']
            previous_report = fn._logical_cost_report or {}
            fn._logical_cost_report = dict(previous_report, selected=choice, reason=panel['reason'],
                candidates=[panel, *previous_report.get('candidates', ())],
                candidate_space=[choice, *[t for t in previous_report.get('candidate_space', (previous,))
                                           if t != choice]])
            if 'candidate_order' in fn._logical_cost_report:
                order = fn._logical_cost_report['candidate_order']
                fn._logical_cost_report['candidate_order'] = [choice, *[t for t in order if t != choice]]
    if replay is not None:
        replay.collecting = False
    if key is not None and observed and dependency_key(fn.definition, compiler=fn.compiler)==dependency:
        cache[key]=(None if choice is None else tuple(choice.items()),tuple(observed),
                    getattr(fn,'_logical_cost_report',None))
        while len(cache)>8:cache.popitem(last=False)
    if choice is None: return bound,schema
    return _binding(bound,schema,choice)


def _search(entry,bound,specs,automatic):
    from .frontend import FrontendError
    from .grid_context import grid_scope
    from .logical_tile_plans import _inspect_execution
    from .logical_candidates import generate, POLICY
    from .candidate_cost import extract, estimate, choose
    from .performance_profile import for_resources
    fn=entry.function;context=fn.resources
    started=perf_counter()
    fixed={n:bound.arguments[n] for n in specs if n not in automatic}
    tensors={n:v for n,v in bound.arguments.items() if hasattr(v,'shape')}
    ranked=generate(specs,tensors,fixed,context)
    performance=for_resources(context,fn.backend,fn.compiler)
    from .logical_baseline import select as select_baseline
    reusable_traces, reusable_profiles = {}, {}
    base_choice, baseline_observed=select_baseline(entry,bound,specs,automatic,
        traces=reusable_traces, source_profiles=reusable_profiles)
    baseline=base_choice or ranked[0]['tiles']
    if baseline!=ranked[0]['tiles']:
        ranked=[dict(tiles=baseline,origin='validated-reference'),
                *[r for r in ranked if r['tiles']!=baseline]][:16]
    anchor=tuple(baseline.items())
    reports=[];observed=list(baseline_observed);estimates={};complete=True
    screening=None;traces={index: reusable_traces[tuple(sorted(row['tiles'].items()))]
        for index, row in enumerate(ranked) if tuple(sorted(row['tiles'].items())) in reusable_traces}
    source_profiles = {index: reusable_profiles[tuple(sorted(row['tiles'].items()))]
        for index, row in enumerate(ranked) if tuple(sorted(row['tiles'].items())) in reusable_profiles}
    refinement_seconds=0.
    errors=(ValueError,TypeError,NotImplementedError,FrontendError)
    reason='no-compatible-calibration'
    if performance is not None:
        from .source_tile_work import source_cost, _UnsupportedSourceWork
        coverage=performance.data.get('coverage',{}).get('source_matrix_expressions')
        if coverage is not None:
            selected=bound.signature.bind(*bound.args,**bound.kwargs)
            selected.arguments.update(baseline)
            if 0 in traces:
                arguments,grid,traced=traces[0]
            else:
                arguments,_,schema=fn._bind_artifact(selected.args,selected.kwargs)
                grid=entry._resolve(schema)
                with grid_scope(grid):traced=fn._trace_bound(arguments)
                traces[0] = arguments, grid, traced
            try:
                if 0 not in source_profiles:
                    source_profiles[0] = source_cost(traced[0],grid)
                count=len(source_profiles[0]['matrices'])
            except _UnsupportedSourceWork:count=None
            if count is None or not coverage[0]<=count<=coverage[1]:
                performance=None
                reason='source-outside-calibration'
    if 0 in traces and 0 not in source_profiles and context.cache_bytes:
        from .coordinate_panels import select as coordinate_panel
        try:
            panel = coordinate_panel(entry, bound, specs, automatic, baseline, tensors, traces[0], observed)
        except errors:
            # A legal baseline may admit loads or static assertions that the trial tile does not.
            return baseline, ()
        if panel is not None:
            fn._logical_cost_report = dict(policy=POLICY, reason=panel['reason'], selected=panel['tiles'],
                candidates=[panel], candidate_space=[panel['tiles'], baseline], planning_seconds=perf_counter()-started)
            return panel['tiles'], observed
    if 0 in traces and 0 in source_profiles and source_profiles[0]['matrices']:
        from .logical_product_reuse import select as select_product
        try:
            from .logical_stream_panel import select as select_stream
            product = select_stream(entry, bound, specs, automatic, baseline, tensors,
                                    traces[0], source_profiles[0], observed)
            if product is None:
                product = select_product(entry, bound, specs, automatic, baseline, tensors,
                                         traces[0], source_profiles[0], observed)
            if (product is None and performance is None and fn.backend == 'c'
                    and len(source_profiles[0]['matrices']) == 2
                    and all(m.get('dtype') == 'bf16' for m in source_profiles[0]['matrices'])):
                from .logical_complete_domain import exact_without_calibration
                product = exact_without_calibration(entry, bound, specs, automatic, ranked, tensors,
                                                    traces, observed, source_profiles[0])
            if product is None and reason == 'no-compatible-calibration' and performance is None:
                from .logical_stream_panel import unpadded_single_trip
                product = unpadded_single_trip(entry, bound, specs, automatic, baseline, ranked,
                                               tensors, traces[0], source_profiles[0], observed)
                if product is None:
                    from .logical_matrix_panel import select as select_matrix_panel
                    observed_before = len(observed)
                    product = select_matrix_panel(entry, bound, specs, automatic, baseline, tensors,
                                                  traces[0], source_profiles[0], observed)
                    if product is None and len(observed) > observed_before:
                        # The fallback also depends on the proposed tile's grid.
                        baseline_observed = observed
        except errors:
            # Retry when the physical plan could not be inspected.
            fn._logical_cost_report = dict(policy=POLICY, reason=reason, selected=baseline,
                                           candidates=ranked, candidate_space=[r["tiles"] for r in ranked])
            return baseline, ()
        if product is not None:
            options = [product['tiles'], *(r['tiles'] for r in ranked if r['tiles'] != product['tiles'])]
            fn._logical_cost_report = dict(policy=POLICY, reason=product['reason'], selected=product['tiles'],
                candidates=[product], candidate_space=options[:16], planning_seconds=perf_counter()-started)
            return product['tiles'], observed
    if (reason == 'source-outside-calibration' and count == 1
            and fn.backend == 'llvm' and context.cache_bytes):
        from .logical_reduction_panel import select
        observed.append((anchor, traces[0][1]))
        try:
            panel = select(entry, bound, specs, automatic, baseline, tensors,
                           traces[0], source_profiles[0], observed)
        except errors:
            # An incomplete bind or resource inspection must remain retryable.
            fn._logical_cost_report = dict(policy=POLICY, reason=reason, selected=baseline,
                                           candidates=ranked, candidate_space=[r['tiles'] for r in ranked])
            return baseline, ()
        if panel is not None:
            options = [panel['tiles'], *(r['tiles'] for r in ranked if r['tiles'] != panel['tiles'])]
            fn._logical_cost_report = dict(policy=POLICY, reason=panel['reason'], selected=panel['tiles'],
                candidates=[panel], candidate_space=options[:16], planning_seconds=perf_counter()-started)
            return panel['tiles'], observed
        baseline_observed = observed
    # Without applicable calibration, preserve the geometry rather than
    # spending cold-start time manufacturing an uncalibrated latency claim.
    if performance is None:
        fn._logical_cost_report=dict(policy=POLICY,reason=reason,
                                     selected=ranked[0]['tiles'],candidates=ranked,
                                     candidate_space=[r['tiles'] for r in ranked])
        if base_choice is None and reason == 'no-compatible-calibration':
            # The binding already uses the geometric anchor. Only a completed
            # exclusion supplies observations that can safely suppress a retry.
            return None, baseline_observed
        selected=bound.signature.bind(*bound.args,**bound.kwargs)
        selected.arguments.update(ranked[0]['tiles'])
        _,_,schema=fn._bind_artifact(selected.args,selected.kwargs)
        grid=entry._resolve(schema)
        return ranked[0]['tiles'],baseline_observed or [(anchor,grid)]
    storage_winner = None
    pending=[0]
    for index in pending:
        row=ranked[index]
        tiles=row['tiles'];key=tuple(tiles.items())
        selected=bound.signature.bind(*bound.args,**bound.kwargs)
        selected.arguments.update(tiles)
        try:
            if index in traces:
                arguments,grid,traced=traces[index]
            else:
                arguments,_,schema=fn._bind_artifact(selected.args,selected.kwargs)
                grid=entry._resolve(schema)
                with grid_scope(grid):traced=fn._trace_bound(arguments)
            observed.append((key,grid))
            refinement_start=perf_counter()
            plan=_inspect_execution(fn,arguments,grid,_traced=traced)
            refinement_seconds+=perf_counter()-refinement_start
            features=extract(plan)
            cost=estimate(features,performance)
            estimates[key]=cost
            reports.append(dict(tiles=tiles,status='inspected',features=features.to_dict(),
                                cost=cost.to_dict()))
            if key==anchor and (cost.upper_ns is None or cost.lower_ns<=0):
                reason='reference-cost-unavailable'
                compact = _compact_resident(entry, bound, specs, automatic, ranked, row,
                                            tensors, plan, features, traces, observed)
                if compact is None and cost.unknown == ('coverage:owner-prepared',):
                    from .logical_complete_domain import refine
                    compact = refine(entry, bound, specs, automatic, ranked, row,
                                     tensors, plan, features, traces, observed)
                if (compact is None and 'coverage:owner-prepared' in cost.unknown
                        and set(cost.unknown) <= {'coverage:owner-prepared', 'coverage:compute:vector_special'}):
                    from .logical_complete_domain import refine_middle
                    compact = refine_middle(entry, bound, specs, automatic, ranked, row,
                                            tensors, plan, features, traces, observed)
                if (compact is None and 'coverage:owner-prepared' in cost.unknown
                        and all(c.startswith('coverage:') for c in cost.unknown)):
                    from .logical_complete_domain import split_full_rows
                    compact = split_full_rows(entry, bound, specs, automatic, ranked, row,
                                              tensors, plan, features, traces, observed)
                if compact is None and all(c.startswith('coverage:') for c in cost.unknown):
                    from .logical_complete_domain import refine_ragged
                    compact = refine_ragged(entry, bound, specs, automatic, ranked, row,
                                            tensors, plan, features, traces, observed)
                if compact is not None:
                    if not any(r['tiles'] == compact['tiles'] for r in ranked):
                        ranked = [*ranked[:15], dict(tiles=compact['tiles'], origin='coverage-fallback')]
                    storage_winner = tuple(compact['tiles'].items())
                    reports.append(compact)
                    reason = compact.get('reason', 'owner-local-packing-reuse')
                break
            if key==anchor:
                from .candidate_screen import screen
                screening,traces=screen(entry,bound,ranked,specs,tensors,context,
                                         initial=traces | {0:(arguments,grid,traced)},
                                         source_profiles=source_profiles)
                pending.extend(selected_index for selected_index in screening['selected_indices']
                               if selected_index)
                observed.extend((tuple(ranked[trace_index]['tiles'].items()),value[1])
                                for trace_index,value in traces.items())
                complete=all(record['status']=='profiled' for record in screening['records'])
        except errors as error:
            complete=False
            reports.append(dict(tiles=tiles,status='unsupported',reason=str(error)))
            if key==anchor:
                reason='reference-plan-unavailable'
                break
    winner = storage_winner or choose(estimates,anchor,performance)
    if winner == anchor and storage_winner is None and screening:
        full = _resident_full_reduction(reports, screening, anchor, context.cache_bytes)
        if full is not None:
            winner = full
            reason = 'resident-single-trip-reduction'
    if winner == anchor and storage_winner is None:
        resident = _resident_preparation_choice(reports, anchor, context.cache_bytes)
        if resident is not None:
            winner = resident
            reason = 'resident-preparation-work'
    if winner == anchor and fn.backend == 'llvm':
        reductions = [n for n in automatic if specs[n].kind == 'reduction']
        if len(reductions) == 1:
            axis = reductions[0]
            spec = specs[axis]
            depth = tensors[spec.tensor].shape[spec.axis]
            if 0 < depth < baseline[axis]:
                exact = baseline | {axis: depth}
                if _prefer_unpadded(baseline, exact, reports):
                    winner = tuple(exact.items())
                    reason = 'unpadded-resident-reduction'
    if storage_winner is None and 0 in traces and 0 in source_profiles:
        from .logical_stream_panel import shared_input_panel
        try:
            panel = shared_input_panel(entry, bound, specs, automatic, dict(winner), tensors,
                                       traces[0], source_profiles[0], observed)
        except errors:
            panel = None
        if panel is not None:
            winner = tuple(panel['tiles'].items())
            reason = panel['reason']
            reports.append(dict(status='source-checked', **panel))
            ranked = [panel, *(r for r in ranked if r['tiles'] != panel['tiles'])][:16]
    def order(row):
        key=tuple(row['tiles'].items())
        value=estimates.get(key)
        score=None if value is None else value.predicted_ns
        if score is None and value is not None:score=value.upper_ns
        return (key!=winner,score is None,float('inf') if score is None else score)
    fn._logical_cost_report=dict(policy=POLICY,profile=performance.digest,
                                 selected=dict(winner),candidates=reports,
                                 screening=screening,
                                 planning_seconds=perf_counter()-started,
                                 refinement_seconds=refinement_seconds,
                                 candidate_space=[r['tiles'] for r in ranked],
                                 candidate_order=[r['tiles'] for r in sorted(ranked,key=order)])
    if storage_winner is not None or reason in ('reference-cost-unavailable','reference-plan-unavailable','owner-local-packing-reuse','unpadded-resident-reduction','complete-domain-work','grouped-tail-work','middle-panel-work','wave-panel-work','resident-preparation-work','resident-single-trip-reduction','shared-input-row-panel'):
        fn._logical_cost_report['reason']=reason
    return dict(winner),observed if complete else ()


def _resident_full_reduction(reports, screening, anchor, cache_bytes):
    """Resolve overlapping predictions when one trip avoids spilling reduction state."""
    records = {tuple(r['tiles'].items()): r for r in screening['records']
               if r['status'] == 'profiled'}
    old = next((r for r in reports if tuple(r['tiles'].items()) == anchor), None)
    if not old or old['status'] != 'inspected' or not cache_bytes:
        return None
    trips = records.get(anchor, {}).get('reduction_trips', ())
    if len(trips) != 1 or trips[0] <= 1:
        return None
    old_cost = old['cost']
    upper = old_cost.get('upper_ns')
    if upper is None or old_cost.get('predicted_ns') is None:
        return None
    old_stores = old_cost['components'].get('compute:za_store', [0, None])[1]
    if old_stores is None or old_stores <= 0:
        return None
    old_bytes = old['features']['storage']['private_reservation_bytes']
    choices = []
    for row in reports:
        key = tuple(row['tiles'].items())
        if row['status'] != 'inspected' or tuple(records.get(key, {}).get('reduction_trips', ())) != (1,):
            continue
        cost = row['cost']
        bound = cost.get('upper_ns')
        stores = cost['components'].get('compute:za_store', [0, None])[1]
        size = row['features']['storage']['private_reservation_bytes']
        if (bound is not None and cost.get('predicted_ns') == bound and bound < upper
                and stores is not None and stores < old_stores and 0 < size < old_bytes
                and size <= cache_bytes):
            choices.append((bound, key))
    return min(choices)[1] if choices else None


def _resident_preparation_choice(reports, anchor, cache_bytes):
    """Break overlapping empirical cost intervals with lowered storage and work."""
    def inspect(row):
        if row['status'] != 'inspected':
            return None
        cost = row['cost']
        if cost['predicted_ns'] is None or cost['upper_ns'] is None:
            return None
        stages = row['features']['stages']
        if len(stages) < 2 or stages[-1]['role'] != 'compute':
            return None
        prep = stages[:-1]
        if any(stage['role'] != 'prepare' for stage in prep):
            return None
        access = stages[-1].get('storage_access')
        if not access or access['unresolved_accesses'] or not access['accessed_bytes']:
            return None
        matrices = {k: v for k, v in row['features']['demands'].items()
                    if k.startswith('compute:matrix_')}
        if not matrices:
            return None
        return (cost, matrices, tuple(stage['invocations'] for stage in prep),
                access['accessed_bytes'])

    incumbent = next((inspect(row) for row in reports if tuple(row['tiles'].items()) == anchor), None)
    if incumbent is None or not cache_bytes:
        return None
    old_cost, old_matrix, old_prep, old_bytes = incumbent
    choices = []
    for row in reports:
        current = inspect(row)
        if current is None:
            continue
        cost, matrix, prep, working_bytes = current
        if (len(prep) != len(old_prep) or sum(prep) >= sum(old_prep)
                or any(new > old for new, old in zip(prep, old_prep))
                or working_bytes >= old_bytes or working_bytes > cache_bytes
                or matrix.keys() != old_matrix.keys()
                or any(bounds[1] is None or old_matrix[k][0] is None
                       or bounds[1] > old_matrix[k][0] for k, bounds in matrix.items())):
            continue
        # The point estimate must gain more than the upper estimate risks.
        gain = old_cost['predicted_ns'] - cost['predicted_ns']
        risk = max(0, cost['upper_ns'] - old_cost['upper_ns'])
        if gain > risk:
            choices.append((risk - gain, tuple(row['tiles'].items())))
    return min(choices)[1] if choices else None


def _prefer_unpadded(anchor, exact, reports):
    """Break a cost-margin tie only with proven reductions in work and storage."""
    inspected = {tuple(r['tiles'].items()): r for r in reports if r['status'] == 'inspected'}
    before, after = (inspected.get(tuple(t.items())) for t in (anchor, exact))
    if before is None or after is None:
        return False
    old_time, new_time = (r['cost']['predicted_ns'] for r in (before, after))
    if old_time is None or new_time is None or new_time >= old_time:
        return False
    old, new = (r['features'] for r in (before, after))
    def tasks(features):
        return [(s['role'], s['owner_tasks'], s['waves'], s['invocations'])
                for s in features['stages']]
    if tasks(old) != tasks(new):
        return False
    work = 'compute:matrix_bf16'
    if work not in old['demands'] or work not in new['demands']:
        return False
    old_min, new_max = old['demands'][work][0], new['demands'][work][1]
    a, b = old['storage'], new['storage']
    return (new_max is not None and old_min is not None and new_max < old_min
            and bool(a['cache_windows']) and bool(b['cache_windows'])
            and b['prepared_packed_bytes'] < a['prepared_packed_bytes']
            and b['private_reservation_bytes'] <= a['private_reservation_bytes'])


def _compact_resident(entry, bound, specs, automatic, ranked, anchor, tensors, plan,
                      features, traces, observed):
    """Inspect a full-reduction tile split when scratch competes with reusable panels."""
    from .logical_tile_plans import inspect_resources
    from .frontend import FrontendError
    fn = entry.function
    context = fn.resources
    parallel = [name for name in automatic if specs[name].kind == 'parallel']
    reduction = [name for name in specs if specs[name].kind == 'reduction']
    if len(parallel) != 1 or len(reduction) != 1 or fn.backend != 'llvm':
        return None
    rows, keys = parallel[0], reduction[0]
    extent = tensors[specs[rows].tensor].shape[specs[rows].axis]
    depth = tensors[specs[keys].tensor].shape[specs[keys].axis]
    reference = anchor['tiles']
    def inspect_option(index, option):
        try:
            if index in traces:
                arguments, grid, traced = traces[index]
            else:
                args = bound.signature.bind(*bound.args, **bound.kwargs)
                args.arguments.update(option['tiles'])
                arguments, _, schema = fn._bind_artifact(args.args, args.kwargs)
                grid = entry._resolve(schema)
                traced = None
            observed.append((tuple(option['tiles'].items()), grid))
            return inspect_resources(fn, arguments, grid, _traced=traced)
        except (ValueError, TypeError, NotImplementedError, FrontendError):
            return None

    if (keys in automatic and 0 < depth < reference[keys]
            and plan['source_matrix_expressions'] >= 2
            and 'compute:matrix_bf16' in features.demands
            and depth % max(1, context.target.sme_bits // 32) == 0):
        # Preserve the single reduction trip and eliminate masked operand work.
        # Collapse output tiles only when enough independent tasks still fit.
        for origin in ('resident-unpadded-domain', 'equal-trip-compact'):
            for index, option in enumerate(ranked):
                tiles = option['tiles']
                if (option.get('origin') != origin or tiles[keys] != depth
                        or (origin == 'equal-trip-compact' and tiles[rows] != reference[rows])):
                    continue
                actual = inspect_option(index, option)
                if actual is None:
                    continue
                workspace = actual['active_worker_workspace_bytes']
                budget = context.cache_bytes // 2 - option['input_residency_bytes']
                if (workspace <= budget and actual['compute_tasks'] >= context.workers
                        and (origin == 'resident-unpadded-domain'
                             or workspace <= plan['active_worker_workspace_bytes'])):
                    if origin == 'equal-trip-compact' and not actual.get('preparation'):
                        from .logical_complete_domain import refine
                        whole = refine(entry, bound, specs, automatic, ranked, option,
                                       tensors, actual, None, traces, observed)
                        if whole is not None:
                            return whole
                    return dict(tiles=tiles, status='storage-qualified',
                                reason='unpadded-resident-reduction',
                                private_workspace_bytes=workspace,
                                private_workspace_budget_bytes=budget)
    if (not extent or reference[rows] != extent or reference[keys] != depth
            or plan['source_matrix_expressions'] < 2
            or 'compute:matrix_bf16' not in features.demands):
        return None
    # Reserve half the private cache for other live streams and transient traffic.
    # Use lowered scratch: grouping may recreate the original full-size allocation.
    choices = [(i,r) for i,r in enumerate(ranked) if r['tiles'][keys] == depth
               and r.get('cache_mode') == 'resident-domain' and extent % r['tiles'][rows] == 0]
    for index, option in sorted(choices, key=lambda pair: -pair[1]['tiles'][rows]):
        width = option['tiles'][rows]
        budget = context.cache_bytes // 2 - option['input_residency_bytes']
        if width >= extent or plan['active_worker_workspace_bytes'] <= budget:
            continue
        actual = inspect_option(index, option)
        if actual is None:
            continue
        prep = actual['preparation']
        if (prep and prep['domain_axes'] and prep['avoided_packed_bytes'] > 0
                and actual['active_worker_workspace_bytes'] <= budget
                and actual['compute_tasks'] >= context.workers
                and actual['compute_tasks'] >= plan['compute_tasks']):
            return dict(tiles=option['tiles'], status='storage-qualified',
                        private_workspace_bytes=actual['active_worker_workspace_bytes'],
                        private_workspace_budget_bytes=budget,
                        avoided_packed_bytes=prep['avoided_packed_bytes'])
    return None
