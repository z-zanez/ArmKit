"""Bound matrix-loop panels using source work and private-cache capacity."""
from math import prod

from .grid_context import grid_scope
from .logical_tiles import rank
from .source_tile_work import source_cost


def _independent_panel(specs, tensors, anchor, row, key, work, resources):
    rt, kt = tensors[specs[row].tensor], tensors[specs[key].tensor]
    m, k = rt.shape[specs[row].axis], kt.shape[specs[key].axis]
    feature = prod(kt.shape[specs[key].axis+1:])
    lanes = resources.target.sme_bits // 32
    # Operand panels compete with FP32 intermediates and the packed operands.
    if len(work['matrices']) < 2 or not work['counts'].get('loop_iterations'):
        return None
    types = {matrix.get('dtype', 'f32') for matrix in work['matrices']}
    if types not in ({'f32'}, {'bf16'}):
        return None
    shapes = {name: tensor.shape for name, tensor in tensors.items()}
    options = dict(lanes=lanes, workers=resources.workers, cache_bytes=resources.cache_bytes,
                   itemsize=max(t.dtype.itemsize for t in tensors.values()))
    cache = resources.cache_bytes
    operand_bytes = 2 * k * feature * 4
    shapes_in_order = [tuple(mat.get('shape', ())) for mat in work['matrices']]
    paired = any(shape == (anchor[row], anchor[key], feature)
                 and (anchor[row], feature, anchor[key]) in shapes_in_order[i + 1:]
                 for i, shape in enumerate(shapes_in_order))
    grain = 2 * lanes
    if paired and types == {'bf16'} and kt.dtype.itemsize == 2 and feature and not (m % grain or k % grain):
        streams = 2 * k * feature * kt.dtype.itemsize
        # With a partial four-vector output bank, trade surplus row width for
        # a complete reduction. Bound row reuse by the live FP32 intermediate.
        if k % (2 * grain) and 4 * m * k > cache // 3 and streams < cache // 2:
            capacity = (cache // 2 - streams) // (4 * (k + 3 * feature))
            for width in range(min(m, capacity) // grain * grain, grain, -grain):
                if m % width == 0:
                    return rank(specs, shapes, fixed={**anchor, row: width, key: k}, **options)[0]
            if capacity >= grain:
                width = min(m, capacity) // grain * grain
                padding = (-m) % width
                if padding > grain:
                    width, padding = grain, 0
                panel = rank(specs, shapes, fixed={**anchor, row: width, key: k}, **options)[0]
                return dict(panel, extra_rows=padding, logical_rows=m)
        # For packed pairs, charge the immutable streams at their storage
        # width. The live FP32 accumulator consumes space for one panel only.
        if operand_bytes > cache // 3:
            for trips in (1, 2):
                if k % (grain * trips):
                    continue
                depth = k // trips
                live = streams + 4 * grain * (depth + 3 * feature)
                if live <= cache:
                    panel = rank(specs, shapes, fixed={**anchor, row: grain, key: depth}, **options)[0]
                    return dict(panel, working_set_bytes=live)
    if operand_bytes <= cache:
        # When the two input streams fit together with one narrow row tile,
        # split the reduction in half. One half can stay hot alongside the
        # accumulator and packed panels without repeatedly scanning tiny blocks.
        full_bytes = operand_bytes + 4 * grain * (k + 3 * feature)
        if (types == {'f32'} and cache // 2 < operand_bytes and full_bytes <= cache
                and m % grain == 0 and k % (2 * lanes) == 0
                and paired):
            tiles = {**anchor, row: grain, key: k // 2}
            return rank(specs, shapes, fixed=tiles, **options)[0]
        # When the streamed operands fit in a third of private L2, keep one
        # reduction trip. Limit accumulator rows to a few physical vectors
        # if materializing the complete intermediate would consume that space.
        if (not feature or operand_bytes > cache // 3 or 4 * m * k <= cache // 3
                or k % grain or m % grain):
            return None
        # Only charge this intermediate if a source product materializes
        # the two logical tile axes in its output.
        if not any(tuple(mat.get('shape', ())[:2]) == (anchor[row], anchor[key])
                   for mat in work['matrices']):
            return None
        max_rows = min(4 * lanes, feature)
        for width in range(max_rows // grain * grain, 0, -grain):
            if m % width:
                continue
            # Half precision packs two reduction elements per outer product.
            # Keep the existing schedule when an exact panel exposes only
            # one row group over which to amortize that preparation.
            if types == {'bf16'} and width == grain:
                return None
            tiles = {**anchor, row: width, key: k}
            candidate = rank(specs, shapes, fixed=tiles, **options)[0]
            # rank charges both streamed operands at accumulator precision.
            # The declared reduction input is already stored at its own width.
            # Keep the conservative charge for the other operand and scratch.
            resident_bytes = candidate['working_set_bytes'] - k * feature * max(0, 4 - kt.dtype.itemsize)
            # Keep headroom for the reduction state beyond the matrix panels.
            if resident_bytes < cache // 2:
                return dict(candidate, working_set_bytes=resident_bytes)
        return None
    # Half outer products consume two reduction elements per accumulator lane.
    packing = 2 if types == {'bf16'} else 1
    width = 2 * lanes
    chosen = None
    while width <= m and width * packing**2 <= k:
        tiles = {**anchor, row: width, key: width * packing**2}
        candidate = rank(specs, shapes, fixed=tiles, **options)[0]
        if candidate['working_set_bytes'] > resources.cache_bytes // 3:
            break
        chosen = candidate
        width *= 2
    if chosen is not None and paired and packing == 1 and k * feature * kt.dtype.itemsize < cache:
        rows, depth = chosen['tiles'][row] * 2, chosen['tiles'][key]
        if m % rows == 0 and k % depth == 0:
            panel = rank(specs, shapes, fixed={**anchor, row: rows, key: depth}, **options)[0]
            if panel['working_set_bytes'] <= cache // 2:
                return dict(panel, fallback=chosen)
    # Packed half inputs can stream a deeper panel without widening the
    # output. Charge the declared input at its storage width, leaving the
    # other operand, intermediate and accumulator at the conservative width.
    if chosen is not None and packing == 2 and kt.dtype.itemsize == 2:
        depth = chosen['tiles'][key] * 2
        if depth < k and k % depth == 0:
            panel = rank(specs, shapes, fixed=chosen['tiles'] | {key: depth}, **options)[0]
            resident_bytes = panel['working_set_bytes'] - depth * feature * (4 - kt.dtype.itemsize)
            if resident_bytes <= cache // 2:
                return dict(panel, working_set_bytes=resident_bytes, fallback=chosen)
        # A narrow accumulator can keep just two exact reduction trips when
        # both half-width inputs and the FP32 intermediate fit together.
        rows, depth = 2 * lanes, k // 2
        if paired and m % rows == 0 and k % (2 * rows) == 0 and depth > chosen['tiles'][key]:
            panel = rank(specs, shapes, fixed={**anchor, row: rows, key: depth}, **options)[0]
            live = panel['private_bytes'] + 2 * depth * feature * kt.dtype.itemsize
            if live <= cache * 5 // 8:
                return dict(panel, working_set_bytes=live, fallback=chosen)
        # Retain the exact reduction panel and reuse its packed inputs over
        # twice as many rows when the live tile fits in half of private L2.
        rows, depth = 2 * chosen['tiles'][row], chosen['tiles'][key]
        if paired and feature == 4 * lanes and m % rows == 0 and k % depth == 0 and depth >= 2 * rows:
            wide = rank(specs, shapes, fixed={**anchor, row: rows, key: depth}, **options)[0]
            live = wide['private_bytes'] + 2 * depth * feature * kt.dtype.itemsize
            if live <= cache // 2:
                return dict(wide, working_set_bytes=live, fallback=chosen)
    # When even one streamed operand exceeds private L2, repeated reduction
    # trips incur another visit to the carried rows. Try a deeper interval
    # while retaining at least half the cache for packing and other readers.
    if chosen is not None and k * feature * kt.dtype.itemsize >= cache:
        depth = chosen['tiles'][key] * 2
        if depth < k and k % depth == 0:
            enlarged = rank(specs, shapes, fixed=chosen['tiles'] | {key: depth}, **options)[0]
            if enlarged['working_set_bytes'] <= cache // 2:
                # Reuse both streamed operands over more output rows while the
                # larger live panel leaves room for packing. Count full tiles,
                # including the work on a partially occupied final row tile.
                best = enlarged
                original_rows = enlarged['tiles'][row]
                original_groups = (m + original_rows - 1) // original_rows
                stream_bytes = k * feature * kt.dtype.itemsize
                outside_cache = max(0, stream_bytes - cache)
                # Count the right panels scanned per row group. The streamed
                # axis may be an output column in one contraction and the
                # reduction axis in another, with distinct right-panel uses.
                scan_bytes = outside_cache * (2 if paired else 1)
                best_groups = original_groups
                for rows in range(original_rows + 2 * lanes, min(depth, m) + 1, 2 * lanes):
                    candidate = rank(specs, shapes, fixed=enlarged['tiles'] | {row: rows}, **options)[0]
                    if candidate['working_set_bytes'] > cache * 5 // 8:
                        break
                    groups = (m + rows - 1) // rows
                    extra_rows = max(0, groups * rows - original_groups * original_rows)
                    # Discount saved scans by the fraction of the operand that
                    # can already reside in private L2. An exact row tile still
                    # saves scans without paying for masked output work.
                    saved = (original_groups - groups) * lanes * scan_bytes
                    if groups < best_groups and extra_rows * stream_bytes <= saved:
                        best_groups = groups
                        best = dict(candidate, extra_rows=extra_rows, logical_rows=m, fallback=enlarged)
                return best
    return chosen


def select(entry, bound, specs, automatic, anchor, tensors, trace, work, observed):
    resources = entry.function.resources
    axes = {specs[name].kind: name for name in automatic}
    if (entry.function.backend != 'llvm' or set(axes) != {'parallel', 'reduction'}
            or not resources.cache_bytes or not resources.target.sme_bits):
        return None
    row, key = axes['parallel'], axes['reduction']
    rs, ks = specs[row], specs[key]
    rt, kt = tensors[rs.tensor], tensors[ks.tensor]
    m, k = rt.shape[rs.axis], kt.shape[ks.axis]
    lanes = resources.target.sme_bits // 32
    grain = 2 * lanes
    grid = trace[1]
    if not grid or grid[0] != (m + anchor[row] - 1) // anchor[row]:
        return None
    if prod(grid[1:]) >= resources.workers:
        panel = _independent_panel(specs, tensors, anchor, row, key, work, resources)
        while panel is not None and panel['tiles'] != anchor:
            expected = ((m + panel['tiles'][row] - 1) // panel['tiles'][row], *grid[1:])
            confirmed = _confirm(entry, bound, panel, expected, work, observed,
                                 'independent-stream-private-panel')
            if confirmed is not None:
                return confirmed
            panel = panel.get('fallback')
        return None
    if (anchor[row] != grain
            or m < resources.workers * grain or m % grain
            or k * prod(kt.shape[ks.axis+1:]) * kt.dtype.itemsize <= resources.cache_bytes
            or not work['counts'].get('loop_iterations')
            or any(mat.get('dtype') != 'bf16' for mat in work['matrices'])):
        return None
    shapes = {name: tensor.shape for name, tensor in tensors.items()}
    options = dict(lanes=lanes, workers=resources.workers, cache_bytes=resources.cache_bytes,
                   itemsize=max(t.dtype.itemsize for t in tensors.values()))
    # Leave cache capacity for packed copies, carried state and intermediate maps.
    # Inspect aligned, power-of-two reduction panels before constructing machine IR.
    limit = resources.cache_bytes // 4
    if rank(specs, shapes, fixed=anchor, **options)[0]['working_set_bytes'] <= limit:
        return None
    width, panel = grain, None
    while width < min(k, anchor[key]):
        tiles = {**anchor, key: width}
        candidate = rank(specs, shapes, fixed=tiles, **options)[0]
        if candidate['working_set_bytes'] > limit:
            break
        panel = candidate
        width *= 2
    if panel is None:
        return None
    return _confirm(entry, bound, panel, grid, work, observed, 'streamed-private-cache-panel')


def _confirm(entry, bound, panel, grid, work, observed, reason):
    tiles = panel['tiles']
    selected = bound.signature.bind(*bound.args, **bound.kwargs)
    selected.arguments.update(tiles)
    args, _, schema = entry.function._bind_artifact(selected.args, selected.kwargs)
    target_grid = entry._resolve(schema)
    if target_grid != grid:
        return None
    with grid_scope(target_grid):
        traced = entry.function._trace_bound(args)
    other = source_cost(traced[0], target_grid)
    base_fmas = work['counts']['matrix_fmas']
    allowance = base_fmas * panel.get('extra_rows', 0) // panel.get('logical_rows', 1)
    if other['counts']['matrix_fmas'] > base_fmas + allowance:
        return None
    observed.append((tuple(tiles.items()), target_grid))
    return dict(tiles=tiles, reason=reason,
                working_set_bytes=panel['working_set_bytes'], source_fmas=other['counts']['matrix_fmas'])


def shared_input_panel(entry, bound, specs, automatic, tiles, tensors, trace, work, observed):
    """Trade a full reduction trip for reuse across more independent output rows."""
    resources = entry.function.resources
    axes = {specs[name].kind: name for name in automatic}
    if (entry.function.backend != 'llvm' or set(axes) != {'parallel', 'reduction'}
            or not resources.cache_bytes or not resources.target.sme_bits
            or len(work['matrices']) < 2 or not work['counts'].get('loop_iterations')):
        return None
    row, key = axes['parallel'], axes['reduction']
    rt, kt = tensors[specs[row].tensor], tensors[specs[key].tensor]
    m, k = rt.shape[specs[row].axis], kt.shape[specs[key].axis]
    feature = prod(kt.shape[specs[key].axis + 1:])
    lanes = resources.target.sme_bits // 32
    grid = trace[1]
    if (not grid or prod(grid[1:]) < resources.workers or tiles[key] != k
            or tiles[row] > 2 * lanes or m % (2 * lanes) or k % (2 * lanes)):
        return None
    domain_bytes = 2 * k * feature * kt.dtype.itemsize
    cache = resources.cache_bytes
    if not cache // 2 < domain_bytes <= cache:
        return None
    shapes = {name: t.shape for name, t in tensors.items()}
    options = dict(lanes=lanes, workers=resources.workers, cache_bytes=cache,
                   itemsize=max(t.dtype.itemsize for t in tensors.values()))
    if rank(specs, shapes, fixed=tiles, **options)[0]['cache_fit']:
        return None
    # Packed half products consume two K elements per lane. Stretch their K
    # panel while keeping the accumulator area comparable to full-word tiles.
    kinds = {matrix.get('dtype', 'f32') for matrix in work['matrices']}
    if len(kinds) != 1 or not kinds <= {'f32','f16','bf16'}:
        return None
    aspect = 1 if kinds == {'f32'} else 4
    # Leave half of private cache for packed copies and carried state.
    chosen = 0
    for width in range(2 * lanes, min(m, k // aspect) + 1, 2 * lanes):
        depth = width * aspect
        tile_bytes = 4 * width * (depth + 3 * feature) + 2 * depth * feature * kt.dtype.itemsize
        if tile_bytes >= cache // 2:
            break
        if not (m % width or k % depth):
            chosen = width
    if chosen <= tiles[row]:
        return None
    depth = aspect * chosen
    if aspect == 1 and k % (2 * depth) == 0:
        longer = 2 * depth
        footprint = 4 * chosen * (longer + 3 * feature) + 2 * longer * feature * kt.dtype.itemsize
        if footprint < cache // 2:
            depth = longer
    candidate = rank(specs, shapes, fixed=tiles | {row: chosen, key: depth},
                     **options)[0]
    return _confirm(entry, bound, candidate, (m // chosen, *grid[1:]), work, observed,
                    'shared-input-row-panel')


def unpadded_single_trip(entry, bound, specs, automatic, anchor, ranked, tensors, trace, work, observed):
    """Discard padded source work when the same programs complete one reduction trip."""
    reductions = [n for n in automatic if specs[n].kind == 'reduction']
    if len(reductions) != 1:
        return None
    key = reductions[0]
    extent = tensors[specs[key].tensor].shape[specs[key].axis]
    if not 0 < extent < anchor[key]:
        return None
    tiles = anchor | {key: extent}
    panel = next((p for p in ranked if p['tiles'] == tiles and p.get('cache_fit')), None)
    if panel is None:
        return None
    selected = bound.signature.bind(*bound.args, **bound.kwargs)
    selected.arguments.update(tiles)
    args, _, schema = entry.function._bind_artifact(selected.args, selected.kwargs)
    grid = entry._resolve(schema)
    observed.append((tuple(tiles.items()), grid))
    if grid != trace[1]:
        return None
    with grid_scope(grid):
        other = source_cost(entry.function._trace_bound(args)[0], grid)
    # Fewer logical FMAs alone can still generate the same padded SME tiles.
    # Require the exact trip to eliminate work from the source graph as well.
    if other['visited_nodes'] >= work['visited_nodes'] or len(work['matrices']) != len(other['matrices']):
        return None
    for before, after in zip(work['matrices'], other['matrices']):
        dtype = before.get('dtype', 'f32')
        if (dtype != after.get('dtype', 'f32') or before['invocations'] != after['invocations']
                or any(b > a for a, b in zip(before['shape'], after['shape']))):
            return None
        # Preserve a full dot group for half inputs when shrinking a contraction.
        if dtype in ('bf16', 'f16') and before['shape'][2] % 2 == 0 and after['shape'][2] % 2:
            return None
    before, after = work['counts'], other['counts']
    if (after.get('matrix_fmas', 0) >= before['matrix_fmas']
            or any(count > before.get(name, 0) for name, count in after.items())):
        return None
    return dict(tiles=tiles, reason='unpadded-single-trip',
                source_fmas=after['matrix_fmas'], working_set_bytes=panel['working_set_bytes'])


def narrower_intermediate(entry, bound, specs, automatic, tiles, observed):
    """Reduce the footprint of a contraction intermediate shared by loop stages."""
    resources = entry.function.resources
    axes = {specs[name].kind: name for name in automatic}
    if (not tiles or len(automatic) != 2 or set(axes) != {'parallel', 'reduction'}
            or not resources.cache_bytes or entry.function.backend != 'llvm'):
        return None
    row, key = axes['parallel'], axes['reduction']
    rows, depth = tiles[row], tiles[key]
    key_spec = specs[key]
    extent = bound.arguments[key_spec.tensor].shape[key_spec.axis]
    lanes = resources.target.sme_bits // 32
    if (not lanes or rows < depth or depth >= extent or extent % depth
            or depth % (2 * lanes) or depth // 2 < 4 * lanes
            or 4 * rows * depth < resources.cache_bytes // 4):
        return None

    fn = entry.function
    def profile(choice):
        selected = bound.signature.bind(*bound.args, **bound.kwargs)
        selected.arguments.update(choice)
        args, _, schema = fn._bind_artifact(selected.args, selected.kwargs)
        grid = entry._resolve(schema)
        observed.append((tuple(choice.items()), grid))
        if not grid or prod(grid[1:]) < resources.workers:
            return grid, None
        with grid_scope(grid):
            kernel, _ = fn._trace_bound(args)
        return grid, source_cost(kernel, grid)

    grid, old = profile(tiles)
    if old is None or not old['counts'].get('loop_iterations'):
        return None
    def streams(work, width):
        mats = work['matrices']
        return (len(mats) >= 2 and all(mat.get('dtype', 'f32') == 'f32' for mat in mats)
                and any(tuple(mat['shape'][:2]) == (rows, width) for mat in mats)
                and any(mat['shape'][2] == width for mat in mats))
    if not streams(old, depth):
        return None
    # Splitting a reduction revisits its row-wise contraction result. Charge
    # one result tile per additional trip before trading depth for capacity.
    spill = 4 * rows * depth - resources.cache_bytes // 4
    result_width = max((mat['shape'][1] for mat in old['matrices']
                        if mat['shape'][0] == rows and mat['shape'][2] == depth),
                       default=0)
    if spill < 4 * rows * result_width:
        return None
    candidate = tiles | {key: depth // 2}
    new_grid, new = profile(candidate)
    if (new_grid != grid or new is None or not streams(new, depth // 2)
            or len(old['matrices']) != len(new['matrices'])):
        return None
    previous, current = old['counts'], new['counts']
    if (current['matrix_fmas'] != previous['matrix_fmas']
            or current.get('memory_read_capacity_bytes', 0) > previous.get('memory_read_capacity_bytes', 0)
            or current.get('memory_write_capacity_bytes', 0) != previous.get('memory_write_capacity_bytes', 0)):
        return None
    return dict(tiles=candidate, reason='cache-sized-contraction-intermediate',
                previous_intermediate_bytes=4 * rows * depth,
                intermediate_bytes=4 * rows * candidate[key], source_fmas=current['matrix_fmas'])
