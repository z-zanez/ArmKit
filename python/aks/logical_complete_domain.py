"""Compare structural work when the calibrated profile covers shared packing only."""
from math import prod

from .candidate_cost import extract
from .frontend import FrontendError
from .logical_tiles import rank
from .logical_tile_plans import _inspect_execution


def _decreases(before, after, name, *, strict):
    left = before.demands.get(name)
    right = after.demands.get(name)
    if not left or not right or left[0] is None or right[1] is None:
        return False
    return right[1] < left[0] if strict else right[1] <= left[0]


def _phase_footprint(plan, input_bytes):
    """Estimate the largest outlined working set for a private single-stage plan."""
    stages = plan['lowered_work']['stages']
    if len(stages) != 1 or stages[0]['role'] != 'compute':
        return None
    access = stages[0].get('storage_access')
    if not access or access['unresolved_accesses'] or access.get('prepared_scope'):
        return None
    phases = [r for r in access['regions'] if r['kind'] in ('arm_stream', 'vector_phase')]
    if not any(r['contains_matrix'] for r in phases):
        return None
    return max(r['accessed_bytes'] for r in phases) + input_bytes


def _inspect_option(entry, bound, index, tiles, traces, observed):
    fn = entry.function
    try:
        if index in traces:
            args, grid, traced = traces[index]
        else:
            selected = bound.signature.bind(*bound.args, **bound.kwargs)
            selected.arguments.update(tiles)
            args, _, schema = fn._bind_artifact(selected.args, selected.kwargs)
            grid, traced = entry._resolve(schema), None
        observed.append((tuple(tiles.items()), grid))
        return _inspect_execution(fn, args, grid, _traced=traced)
    except (ValueError, TypeError, NotImplementedError, FrontendError):
        return None


def _may_reduce_wave_rows(extent, width, logical, physical, workers, *, panel=None):
    """Screen row panels by the estimated maximum row count per worker across waves."""
    from .grid_grouping import candidate_widths
    if logical[0] != (extent + width - 1) // width or logical[1:] != physical[1:]:
        return True
    groups = [w for w in candidate_widths(logical, workers)
              if (logical[0] + w - 1) // w == physical[0]]
    if not groups:
        return True
    independent = prod(physical[1:])
    panel = extent if panel is None else panel
    programs = (extent + panel - 1) // panel
    panel_waves = (programs * independent + workers - 1) // workers
    grouped_waves = (prod(physical) + workers - 1) // workers
    return panel_waves * panel < grouped_waves * max(groups) * width


def refine(entry, bound, specs, automatic, ranked, anchor, tensors, base, features,
           traces, observed):
    """Compare complete domains; resource-only incumbents defer work inspection."""
    fn = entry.function
    if (fn.backend != 'llvm' or len(automatic) != 2
            or (base.get('source_matrix_expressions') or 0) < 2 or base['preparation']
            or (features is not None and 'compute:matrix_bf16' not in features.demands)):
        return None
    axes = {specs[n].kind: n for n in automatic}
    if set(axes) != {'parallel', 'reduction'}:
        return None
    rows, keys = axes['parallel'], axes['reduction']
    m, k = (tensors[specs[n].tensor].shape[specs[n].axis] for n in (rows, keys))
    old = anchor['tiles']
    lanes = max(1, fn.resources.target.sme_bits // 32)
    if not m or not k or m % lanes or k % lanes:
        return None

    logical = base.get('logical_grid', base['physical_grid'])
    physical = base['physical_grid']
    # Padding can come from grouping logical programs or from the final
    # logical tile itself. Require the latter grid to follow the parallel axis.
    width = old[rows]
    row_tail = logical[0] == (m + width - 1) // width and m % width != 0
    partial = (len(physical) > 1 and logical[0] > physical[0] > 1
               and (logical[0] % physical[0] != 0 or row_tail) and old[keys] >= k
               and prod(physical[1:]) >= fn.resources.workers)
    if features is None:
        if old[keys] != k or not partial:
            return None
        if not _may_reduce_wave_rows(m, width, logical, physical, fn.resources.workers):
            return refine_middle(entry, bound, specs, automatic, ranked, anchor, tensors,
                                 base, None, traces, observed)
    if old[keys] == k and not partial:
        return None
    # Prefer a single tile. If it exceeds cache, consider just removing padding
    # from a single reduction trip while retaining the output grouping.
    whole = old | {rows: m, keys: k}
    index = next((i for i, r in enumerate(ranked) if r['tiles'] == whole), None)
    if index is None:
        itemsize = max(t.dtype.itemsize for t in tensors.values())
        shapes = {name: t.shape for name, t in tensors.items()}
        option = rank(specs, shapes, lanes=lanes, workers=fn.resources.workers,
                      cache_bytes=fn.resources.cache_bytes, fixed=whole, itemsize=itemsize)[0]
    else:
        option = ranked[index]
    if features is None and option['working_set_bytes'] > fn.resources.cache_bytes:
        return None
    if partial and option.get('compute_tasks', 0) >= fn.resources.workers:
        budget = fn.resources.cache_bytes
        inputs = option['input_residency_bytes']
        if inputs + 4 * m * k <= budget:
            plan = _inspect_option(entry, bound, index, whole, traces, observed)
            if (plan is not None and plan['physical_grid'] == [1, *physical[1:]]
                    and not plan['preparation'] and plan['active_worker_workspace_bytes'] <= budget):
                footprint = _phase_footprint(plan, inputs)
                if footprint is not None and footprint <= budget:
                    choice = _compare_tail_plan(entry, bound, ranked, whole, old, traces, observed,
                                                plan, footprint, features)
                    if choice is not None:
                        if (features is None and prod(physical[1:]) % fn.resources.workers
                                and plan['active_worker_workspace_bytes'] + inputs > budget):
                            smaller = _private_panel(entry, bound, ranked, plan, whole,
                                                     rows, m, lanes, budget, traces, observed)
                            if smaller is not None:
                                return smaller
                        return choice
    if old[keys] == k:
        return None
    if (option.get('working_set_bytes', fn.resources.cache_bytes + 1) > fn.resources.cache_bytes
            or option.get('compute_tasks', 0) < fn.resources.workers):
        if old[keys] <= k:
            return None
        compact = old | {keys: k}
        index = next((i for i, r in enumerate(ranked) if r['tiles'] == compact), None)
        if index is None:
            return None
        option = ranked[index]
    tiles = option['tiles']
    plan = _inspect_option(entry, bound, index, tiles, traces, observed)
    if plan is None:
        return None
    footprint = plan['active_worker_workspace_bytes'] + option['input_residency_bytes']
    if (plan['physical_grid'] != base['physical_grid'] or plan['preparation']
            or footprint > fn.resources.cache_bytes):
        return None
    after = extract(plan)
    matrix = 'compute:matrix_bf16'
    if not _decreases(features, after, matrix, strict=False):
        return None
    if not (_decreases(features, after, matrix, strict=True)
            or _decreases(features, after, 'compute:scalar_control', strict=True)):
        return None
    return dict(tiles=tiles, status='work-qualified', reason='complete-domain-work',
                estimated_resident_bytes=footprint, physical_grid=plan['physical_grid'],
                matrix_bounds_before=features.demands[matrix], matrix_bounds_after=after.demands[matrix])

def _incumbent_features(entry, bound, ranked, tiles, traces, observed):
    index = next((i for i, record in enumerate(ranked) if record['tiles'] == tiles), None)
    plan = _inspect_option(entry, bound, index, tiles, traces, observed)
    return None if plan is None else extract(plan)


def _compare_tail_plan(entry, bound, ranked, whole, incumbent, traces, observed, plan,
                       footprint, before):
    if before is None:
        # The unpadded incumbent has already passed the resource check. Request
        # instruction counts only after the challenger passes the cache check.
        before = _incumbent_features(entry, bound, ranked, incumbent, traces, observed)
        if before is None:
            return None
    after = extract(plan)
    matrix = 'compute:matrix_bf16'
    if not _decreases(before, after, matrix, strict=True):
        return None
    return dict(tiles=whole, status='work-qualified', reason='grouped-tail-work',
                estimated_phase_bytes=footprint, physical_grid=plan['physical_grid'],
                matrix_bounds_before=before.demands[matrix], matrix_bounds_after=after.demands[matrix])


def _private_panel(entry, bound, ranked, full, tiles, row, extent, lanes, budget,
                   traces, observed):
    """Compare one cache-fitting panel when the full private reservation is tight."""
    from .logical_candidates import middle_panel
    width = middle_panel(extent, lanes)
    if width is None:
        return None
    target = tiles | {row: width}
    index = next((i for i, r in enumerate(ranked) if r['tiles'] == target), None)
    if index is None:
        return None
    workers = entry.function.resources.workers
    heads = prod(full['physical_grid'][1:])
    programs = (extent + width - 1) // width
    waves = lambda tasks: (tasks + workers - 1) // workers
    if waves(programs * heads) * width >= waves(heads) * extent:
        return None
    panel = _inspect_option(entry, bound, index, target, traces, observed)
    if (panel is None or panel['preparation']
            or panel['physical_grid'] != [programs, *full['physical_grid'][1:]]):
        return None
    resident = panel['active_worker_workspace_bytes'] + ranked[index]['input_residency_bytes']
    if resident > budget:
        return None
    before, after = extract(full), extract(panel)
    matrix = 'compute:matrix_bf16'
    if before.unknown or after.unknown or not _decreases(before, after, matrix, strict=True):
        return None
    # Conversion and memory issue compete with the savings in matrix work.
    # Require a lower combined upper estimate and fewer memory issues alone.
    kinds = ('compute:memory_issue', 'compute:vector_convert')
    old = [before.demands.get(k) for k in kinds]
    new = [after.demands.get(k) for k in kinds]
    if any(not v or v[1] is None for v in old + new):
        return None
    if new[0][1] >= old[0][1] or sum(v[1] for v in new) >= sum(v[1] for v in old):
        return None
    return dict(tiles=target, status='work-qualified', reason='private-panel-work',
                estimated_resident_bytes=resident, physical_grid=panel['physical_grid'],
                matrix_bounds_before=before.demands[matrix], matrix_bounds_after=after.demands[matrix])


def _strict_split_work(before, after):
    matrix = 'compute:matrix_bf16'
    if not _decreases(before, after, matrix, strict=True):
        return False
    # Scalar control and vector arithmetic must stay bounded. Memory and
    # register conversion counts share a conservative combined work check.
    for name in ('compute:scalar_control', 'compute:vector_alu'):
        old, new = before.demands.get(name), after.demands.get(name)
        if not old or not new or old[1] is None or new[1] is None or new[1] > old[1]:
            return False
    kinds = ('compute:memory_issue', 'compute:vector_convert')
    old = [before.demands.get(k) for k in kinds]
    new = [after.demands.get(k) for k in kinds]
    if (any(not b or b[0] is None for b in old) or any(not b or b[1] is None for b in new)
            or new[0][1] >= old[0][0] or sum(v[1] for v in new) >= sum(v[0] for v in old)):
        return False
    return True


def _late_task_work(before, after, full_waves, panel_waves):
    """Compare work if the last dispatch is delayed by one task duration."""
    groups = (('matrix_bf16',), ('memory_issue',),
              ('vector_alu', 'vector_convert', 'vector_special', 'predicate', 'scalar_control'))
    for group in groups:
        previous = [before.demands.get('compute:' + k, (0, 0))[1] for k in group]
        current = [after.demands.get('compute:' + k, (0, 0))[1] for k in group]
        if None in previous or None in current or not sum(previous):
            return False
        # Bounds already count all waves. Add the work of one task to each.
        if sum(current) * (panel_waves + 1) * full_waves >= sum(previous) * (full_waves + 1) * panel_waves:
            return False
    return True


def split_full_rows(entry, bound, specs, automatic, ranked, anchor, tensors,
                    base, before, traces, observed):
    """Price exact row splits across partially occupied worker waves."""
    resources = entry.function.resources
    axes = {specs[name].kind: name for name in automatic}
    if (entry.function.backend != 'llvm' or len(automatic) != 2
            or set(axes) != {'parallel', 'reduction'} or base['preparation']
            or not resources.cache_bytes or before.unknown
            or 'compute:matrix_bf16' not in before.demands
            or (base.get('source_matrix_expressions') or 0) < 2):
        return None
    row, key = axes['parallel'], axes['reduction']
    extent, depth = (tensors[specs[n].tensor].shape[specs[n].axis] for n in (row,key))
    grid = base['physical_grid']
    if (anchor['tiles'][row] != extent or anchor['tiles'][key] != depth
            or not grid or grid[0] != 1 or base['logical_grid'] != grid):
        return None
    independent = prod(grid[1:])
    workers = resources.workers
    if independent < workers or independent % workers == 0:
        return None
    full_waves = (independent + workers - 1) // workers
    from .logical_candidates import middle_panel
    lanes = max(1, resources.target.sme_bits // 32)
    middle = middle_panel(extent, lanes)
    regular, equal = [], []
    for i, option in enumerate(ranked):
        tiles = option['tiles']
        width = tiles[row]
        if tiles[key] != depth or width >= extent or extent % width or width % lanes:
            continue
        parts = extent // width
        waves = (parts * independent + workers - 1) // workers
        peak_rows = waves * width
        if peak_rows < full_waves * extent:
            regular.append((parts, i, waves))
        elif peak_rows == full_waves * extent and middle is not None and width >= middle:
            equal.append((parts, i, waves))

    # Retain the coarsest ordinary split. For equal peak work, limit
    # replication using the existing geometric midpoint and try one finer tile.
    choices = []
    regular_candidate = min(regular, default=None)
    if regular_candidate is not None:
        choices.append(('full-row-wave-split', regular_candidate))
    if equal:
        choices.append(('delayed-task-row-split', max(equal, key=lambda x: x[0])))
        if regular_candidate is not None:
            regular_parts, _, _ = regular_candidate
            if extent // regular_parts < middle:
                # Inspect the larger panel before replicating more input panels.
                choices.reverse()
    for reason, (parts, index, waves) in choices:
        option = ranked[index]
        plan = _inspect_option(entry, bound, index, option['tiles'], traces, observed)
        if (plan is None or plan['preparation'] or plan['physical_grid'] != [parts, *grid[1:]]
                or plan['logical_grid'] != plan['physical_grid']):
            continue
        resident = plan['active_worker_workspace_bytes'] + option['input_residency_bytes']
        if resident > resources.cache_bytes:
            continue
        after = extract(plan)
        if after.unknown:
            continue
        if reason == 'full-row-wave-split':
            if not _strict_split_work(before, after):
                continue
        elif not _late_task_work(before, after, full_waves, waves):
            continue
        matrix = 'compute:matrix_bf16'
        return dict(tiles=option['tiles'], status='work-qualified', reason=reason,
                    estimated_resident_bytes=resident, physical_grid=plan['physical_grid'],
                    full_waves=full_waves, panel_waves=waves,
                    matrix_bounds_before=before.demands[matrix], matrix_bounds_after=after.demands[matrix])
    return None


def _less_panel_work(before, after):
    if not _decreases(before, after, 'compute:matrix_bf16', strict=True):
        return False
    counts = {}
    for kind in ('vector_convert', 'scalar_control', 'memory_issue'):
        name = 'compute:' + kind
        old, new = before.demands.get(name), after.demands.get(name)
        if not old or not new or old[1] is None or None in new:
            return False
        counts[kind] = new[1] - old[1]
        if kind == 'memory_issue' and new[0] > old[1]:
            return False
    # Both count lowered vector instructions. When memory bounds overlap,
    # account for the conversion work saved in forming the operand panels.
    return (counts['scalar_control'] <= 0 and counts['vector_convert'] <= 0
            and counts['memory_issue'] + counts['vector_convert'] < 0)


def refine_middle(entry, bound, specs, automatic, ranked, anchor, tensors, base, before,
                  traces, observed):
    """Price an unpadded intermediate panel when the incumbent lacks calibration."""
    fn = entry.function
    if (fn.backend != 'llvm' or len(automatic) != 2 or base['preparation']
            or (base['source_matrix_expressions'] or 0) < 2
            or (before is not None and 'compute:matrix_bf16' not in before.demands)):
        return None
    axes = {specs[n].kind: n for n in automatic}
    if set(axes) != {'parallel', 'reduction'}:
        return None
    row, key = axes['parallel'], axes['reduction']
    depth = tensors[specs[key].tensor].shape[specs[key].axis]
    unpadded = before is None
    incumbent_depth = anchor['tiles'][key]
    if unpadded and incumbent_depth != depth:
        return None
    if not unpadded and incumbent_depth <= depth:
        return None
    from .logical_candidates import middle_panel
    extent = tensors[specs[row].tensor].shape[specs[row].axis]
    width = middle_panel(extent, max(1, fn.resources.target.sme_bits // 32))
    if unpadded and (width is None or not _may_reduce_wave_rows(
            extent, anchor['tiles'][row], base['logical_grid'], base['physical_grid'],
            fn.resources.workers, panel=width)):
        return None
    for i, option in enumerate(ranked):
        if option['tiles'][row] != width or option['tiles'][key] != depth:
            continue
        tiles = option['tiles']
        if tiles[row] <= anchor['tiles'][row] or option['compute_tasks'] < fn.resources.workers:
            return None
        plan = _inspect_option(entry, bound, i, tiles, traces, observed)
        if (not plan or plan['preparation'] or plan['compute_tasks'] < fn.resources.workers
                or plan['physical_grid'][1:] != base['physical_grid'][1:]
                or plan['physical_grid'][0] >= base['physical_grid'][0]):
            return None
        footprint = plan['active_worker_workspace_bytes'] + option['input_residency_bytes']
        if footprint > fn.resources.cache_bytes:
            return None
        after = extract(plan)
        if unpadded:
            if after.unknown:
                return None
            before = _incumbent_features(entry, bound, ranked, anchor['tiles'], traces, observed)
            if before is None or before.unknown:
                return None
        matrix = 'compute:matrix_bf16'
        if not _less_panel_work(before, after):
            return None
        return dict(tiles=tiles, status='work-qualified', reason='wave-panel-work' if unpadded else 'middle-panel-work',
                    estimated_resident_bytes=footprint, physical_grid=plan['physical_grid'],
                    matrix_bounds_before=before.demands[matrix], matrix_bounds_after=after.demands[matrix])
    return None


def _upper(features, name):
    return features.demands.get('compute:' + name, (None, None))[1]


def _exact_ragged(entry, bound, ranked, tiles, traces, observed, base, incumbent, *, plan=None):
    """Keep the original grid if a single key panel avoids extra ZA exports."""
    for i, option in enumerate(ranked):
        if option['tiles'] != tiles:
            continue
        if plan is None:
            plan = _inspect_option(entry, bound, i, tiles, traces, observed)
        if (not plan or plan['preparation'] or plan['physical_grid'] != base['physical_grid']
                or plan['logical_grid'] != base['logical_grid']):
            return None
        size = plan['active_worker_workspace_bytes'] + option['input_residency_bytes']
        if size > entry.function.resources.cache_bytes:
            return None
        exact = extract(plan)
        if exact.unknown or len(exact.stages) != 1:
            return None
        # Vector loads/stores can replace arithmetic in the packing sequence.
        # Bound their combined instruction count as well as matrix and ZA work.
        names = ('matrix_bf16', 'za_read', 'vector_alu', 'memory_issue')
        candidate = {name: _upper(exact, name) for name in names}
        prior = {name: _upper(incumbent, name) for name in names}
        if None in candidate.values() or None in prior.values():
            return None
        if (candidate['matrix_bf16'] > prior['matrix_bf16']
                or candidate['za_read'] >= prior['za_read']
                or candidate['vector_alu'] >= prior['vector_alu']
                or candidate['vector_alu'] + candidate['memory_issue']
                > prior['vector_alu'] + prior['memory_issue']):
            return None
        return dict(tiles=tiles, status='work-qualified', reason='ragged-exact-exports',
                    physical_grid=plan['physical_grid'], estimated_resident_bytes=size)
    return None


def _matrix_panel_work(profile, lanes):
    """Estimate BF16 outer-product instructions and charge for active edge tiles."""
    issues = edges = 0
    for matrix in profile['matrices']:
        m, n, k = matrix['shape']
        copies = matrix['invocations']
        rows = (m + lanes - 1) // lanes
        cols = (n + lanes - 1) // lanes
        # BFMOPA consumes a pair along K per accumulator tile.
        issues += copies * rows * cols * ((k + 1) // 2)
        edges += copies * ((m % lanes != 0) * cols + (n % lanes != 0) * rows
                           + (k % 2) * rows * cols)
    return issues, edges


def _contained_panel_work(before, after):
    for left, right in zip(before['matrices'], after['matrices']):
        if (right.get('dtype') != 'bf16' or left.get('dtype') != 'bf16'
                or left['invocations'] != right['invocations']
                or any(a > b for a, b in zip(right['shape'], left['shape']))):
            return False
    if len(after['matrices']) != len(before['matrices']):
        return False
    a, b = before['counts'], after['counts']
    if (a.get('loop_iterations', 0) != b.get('loop_iterations', 0)
            or any(b.get(name, 0) > a.get(name, 0) for name in set(a) | set(b))):
        return False
    return True


def _padding_savings(before, after, lanes):
    if not lanes or not _contained_panel_work(before, after):
        return None
    padded, _ = _matrix_panel_work(before, lanes)
    exact, edge_budget = _matrix_panel_work(after, lanes)
    if padded - exact > edge_budget:
        return padded - exact, edge_budget
    return None


def _wider_rows(entry, bound, specs, axes, tensors, tiles, grid, profile, observed):
    """Trade repeated right-operand reads for wider rows at a fixed reduction width."""
    from .grid_context import grid_scope
    from .source_tile_work import source_cost

    fn = entry.function
    workers = fn.resources.workers
    lanes = fn.resources.target.sme_bits // 32
    row = axes['parallel']
    extent = tensors[specs[row].tensor].shape[specs[row].axis]
    width = tiles[row]
    if not lanes or width % lanes or grid[0] != (extent + width - 1) // width:
        return None
    tasks = prod(grid)
    batches = prod(grid[1:])

    def rank(rows):
        blocks = (extent + rows - 1) // rows
        waves = (blocks * batches + workers - 1) // workers
        # One BF16 right-panel pack traverses roughly as many lane groups
        # as the matrix instructions for one accumulator panel of output rows.
        return blocks * rows, waves * (rows // lanes + 1), rows

    current = rank(width)
    limit = min(2 * width, ((extent + 2 * lanes - 1) // (2 * lanes)) * lanes)
    choices = [current]
    for rows in range(width + lanes, limit + 1, lanes):
        blocks = (extent + rows - 1) // rows
        score = rank(rows)
        if (blocks < grid[0] and blocks * batches >= workers and score[0] <= current[0]
                and score[1] < current[1]):
            choices.append(score)
    wider = min(choices)[2]
    if wider == width:
        return None
    parts = (extent + wider - 1) // wider
    reduced_tasks = parts * batches
    waves = (tasks + workers - 1) // workers
    reduced_waves = (reduced_tasks + workers - 1) // workers

    candidate = tiles | {row: wider}
    binding = bound.signature.bind(*bound.args, **bound.kwargs)
    binding.arguments.update(candidate)
    args, _, schema = fn._bind_artifact(binding.args, binding.kwargs)
    proposed = entry._resolve(schema)
    observed.append((tuple(candidate.items()), proposed))
    if tuple(proposed) != (parts, *grid[1:]):
        return None
    with grid_scope(proposed):
        graph, outputs = fn._trace_bound(args)[:2]
    if outputs != ('none', ()):
        return None
    cost = source_cost(graph, proposed)
    original, enlarged = profile['matrices'], cost['matrices']
    if len(enlarged) != 2 or any(
            old['shape'][0] != width or new['shape'] != (wider, *old['shape'][1:])
            or new.get('dtype') != 'bf16' or old['invocations'] * reduced_tasks != new['invocations'] * tasks
            for old, new in zip(original, enlarged)):
        return None
    old_work, _ = _matrix_panel_work(profile, lanes)
    new_work, _ = _matrix_panel_work(cost, lanes)
    if new_work > old_work:
        return None
    reads = cost['counts']['memory_read_capacity_bytes']
    prior = profile['counts']['memory_read_capacity_bytes']
    if reads >= prior or reads * reduced_waves * tasks >= prior * waves * reduced_tasks:
        return None
    io = reads + cost['counts'].get('memory_write_capacity_bytes', 0)
    panels = sum(m['shape'][0] * m['shape'][1] * 4 for m in enlarged)
    if io + reduced_tasks * panels > reduced_tasks * fn.resources.cache_bytes:
        return None
    return dict(tiles=candidate, reason='source-row-reuse', grid_before=grid, grid_after=proposed,
                read_capacity_before=prior, read_capacity_after=reads)


def exact_without_calibration(entry, bound, specs, automatic, ranked, tensors, traces, observed, profile):
    """Screen fixed-grid padding using source estimates, then inspect an ambiguous pair."""
    axes = {specs[name].kind: name for name in automatic}
    if set(axes) != {'parallel', 'reduction'}:
        return None
    key = axes['reduction']
    depth = tensors[specs[key].tensor].shape[specs[key].axis]
    tiles = ranked[0]['tiles']
    if not 0 < depth <= tiles[key]:
        return None
    exact = tiles | {key: depth}
    index = next((i for i, row in enumerate(ranked) if row['tiles'] == exact), None)
    if index is None:
        return None
    args, grid, traced = traces[0]
    if traced[1] != ('none', ()) or not grid or grid[0] < 2:
        return None
    if depth == tiles[key]:
        return _wider_rows(entry, bound, specs, axes, tensors, tiles, grid, profile, observed)
    from .grid_context import grid_scope
    from .source_tile_work import source_cost
    fn = entry.function
    selected = bound.signature.bind(*bound.args, **bound.kwargs)
    selected.arguments.update(exact)
    alt_args, _, schema = fn._bind_artifact(selected.args, selected.kwargs)
    alt_grid = entry._resolve(schema)
    observed.append((tuple(exact.items()), alt_grid))
    if alt_grid != grid:
        return None
    with grid_scope(grid):
        alt_trace = fn._trace_bound(alt_args)
    traces[index] = alt_args, grid, alt_trace
    if alt_trace[1] != traced[1]:
        return None
    alternative = source_cost(alt_trace[0], grid)
    counts = alternative['counts']
    io_bytes = counts.get('memory_read_capacity_bytes', 0) + counts.get('memory_write_capacity_bytes', 0)
    panel_bytes = sum(m * n * 4 for m, n, _ in (v['shape'] for v in alternative['matrices']))
    saving = _padding_savings(profile, alternative, fn.resources.target.sme_bits // 32)
    if ((saving or _contained_panel_work(profile, alternative))
            and io_bytes / prod(grid) + panel_bytes <= fn.resources.cache_bytes):
        wider = _wider_rows(entry, bound, specs, axes, tensors, exact, grid, alternative, observed)
        if wider is not None:
            return wider
        if saving:
            return dict(tiles=exact, reason='source-panel-padding', estimated_saved_issues=saving[0],
                        estimated_edge_issues=saving[1])
    base = _inspect_execution(entry.function, args, grid, _traced=traced)
    before = extract(base)
    if (base['preparation'] or tuple(base['physical_grid']) != tuple(grid)
            or before.unknown or len(before.stages) != 1):
        return None
    candidate = _inspect_execution(fn, alt_args, grid, _traced=alt_trace)
    return _exact_ragged(entry, bound, ranked, exact, traces, observed, base, before, plan=candidate)


def _combine_reduction_tiles(entry, bound, specs, tensors, tiles, plan, work, traces, observed):
    """Combine reduction tiles on the same worker grid when the complete panel fits."""
    resources = entry.function.resources
    names = ('matrix_bf16', 'vector_alu', 'memory_issue', 'za_read')
    prior = [_upper(work, name) for name in names]
    if None in prior:
        return None
    shapes = {name: tensor.shape for name, tensor in tensors.items()}
    option, = rank(specs, shapes, lanes=resources.target.sme_bits // 32, workers=resources.workers,
                   cache_bytes=resources.cache_bytes, fixed=tiles,
                   itemsize=max(t.dtype.itemsize for t in tensors.values()))
    if option['working_set_bytes'] > resources.cache_bytes:
        return None
    combined = _inspect_option(entry, bound, None, tiles, traces, observed)
    if (not combined or combined['preparation'] or combined['logical_grid'] != plan['logical_grid']
            or combined['physical_grid'] != plan['physical_grid']):
        return None
    size = combined['active_worker_workspace_bytes'] + option['input_residency_bytes']
    if size > resources.cache_bytes:
        return None
    profile = extract(combined)
    counts = [_upper(profile, name) for name in names]
    if profile.unknown or len(profile.stages) != 1 or None in counts:
        return None
    matrix, vector, memory, exports = counts
    # ZA exports and memory issues use different resources. Counts alone do
    # not justify exchanging extra accumulator exports for fewer memory issues.
    if matrix >= prior[0] or vector >= prior[1] or memory >= prior[2] or exports > prior[3]:
        return None
    return dict(tiles=tiles, status='work-qualified', reason='single-reduction-panel',
                physical_grid=combined['physical_grid'], estimated_resident_bytes=size)


def refine_ragged(entry, bound, specs, automatic, ranked, anchor, tensors,
                  base, before, traces, observed):
    """Compare a padded reduction with joint or grid-preserving ragged panels."""
    resources = entry.function.resources
    axes = {specs[n].kind: n for n in automatic}
    if (entry.function.backend != 'llvm' or set(axes) != {'parallel', 'reduction'}
            or base['preparation'] or before.unknown or len(before.stages) != 1
            or 'compute:matrix_bf16' not in before.demands
            or (base.get('source_matrix_expressions') or 0) < 2):
        return None
    row, key = axes['parallel'], axes['reduction']
    extent = tensors[specs[row].tensor].shape[specs[row].axis]
    depth = tensors[specs[key].tensor].shape[specs[key].axis]
    tile = anchor['tiles']
    grid, logical = base['physical_grid'], base['logical_grid']
    lanes = resources.target.sme_bits // 32
    if not (0 < depth < tile[key] and depth % lanes and grid[0] > 1
            and grid[1:] == logical[1:] and logical[0] == (extent + tile[row] - 1) // tile[row]):
        return None
    grouped = grid[0] < logical[0]
    for i, option in enumerate(ranked):
        proposal = option['tiles']
        if grouped:
            if proposal != (tile | {key: depth}):
                continue
        elif option.get('origin') != 'joint-tail-panels':
            continue
        else:
            parts = (extent + proposal[row] - 1) // proposal[row]
            tasks = parts * prod(grid[1:])
            waves = (tasks + resources.workers - 1) // resources.workers
            # Two separately rounded SME output panels can consume an extra
            # group of ZA columns. Try removing key padding on the existing
            # grid first if it also fits within the joint plan's busiest wave.
            columns = (depth + lanes - 1) // lanes
            split_columns = (depth + proposal[key] - 1) // proposal[key] * (proposal[key] // lanes)
            joint_rows = waves * proposal[row]
            incumbent_rows = before.stages[0]['waves'] * tile[row]
            compare_exact = (columns < split_columns
                             and incumbent_rows * columns <= joint_rows * split_columns
                             and _upper(before, 'za_read') is not None)
            if tasks < resources.workers or proposal[row] <= tile[row] or joint_rows > incumbent_rows:
                if compare_exact:
                    return _exact_ragged(entry, bound, ranked, tile | {key: depth}, traces,
                                         observed, base, before)
                return None
        plan = _inspect_option(entry, bound, i, proposal, traces, observed)
        if plan is None or plan['preparation']:
            return None
        expected_parts = (extent + proposal[row] - 1) // proposal[row]
        if tuple(plan['logical_grid']) != (expected_parts, *logical[1:]):
            return None
        if grouped and plan['physical_grid'] != grid:
            return None
        if not grouped and plan['physical_grid'] != plan['logical_grid']:
            return None
        working_set = plan['active_worker_workspace_bytes'] + option['input_residency_bytes']
        if working_set > resources.cache_bytes:
            return None
        after = extract(plan)
        if after.unknown or len(after.stages) != 1:
            return None
        qualifies = True
        for name in ('matrix_bf16', 'memory_issue', 'vector_alu'):
            prior, current = _upper(before, name), _upper(after, name)
            if (prior is None or current is None or current > prior
                    or (name != 'matrix_bf16' and current == prior)):
                qualifies = False
                break
        if not grouped and compare_exact:
            # Compare against the plan that would actually be dispatched. A
            # joint split may already have eliminated more operand reloads.
            extra_exports = _upper(after, 'za_read')
            if not qualifies or (extra_exports is not None and extra_exports > _upper(before, 'za_read')):
                exact = _exact_ragged(entry, bound, ranked, tile | {key: depth}, traces,
                                      observed, base, after if qualifies else before)
                if exact is not None:
                    return exact
        if not qualifies:
            return None
        if not grouped and proposal[key] < depth:
            combined = _combine_reduction_tiles(entry, bound, specs, tensors, proposal | {key: depth},
                                                plan, after, traces, observed)
            if combined is not None:
                return combined
        return dict(tiles=proposal, status='work-qualified', reason='ragged-panel-work',
                    physical_grid=plan['physical_grid'], estimated_resident_bytes=working_set)
    return None
