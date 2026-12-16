"""One structural candidate space for ordinary selection and measured tuning.

Geometry proposes candidates; only lowering can establish feasibility. No
operator name, precision-specific winner, or exact problem size participates.
"""
import math

POLICY = 'structural-logical-candidates-v2'


def compact_reduction(tiles, specs, tensors, fixed, resources):
    reductions = [name for name, spec in specs.items() if spec.kind == 'reduction' and name not in fixed]
    if not reductions or not resources.target.sme_bits:
        return None
    name, = reductions
    spec = specs[name]
    extent = tensors[spec.tensor].shape[spec.axis]
    if not extent:
        return None
    trips = math.ceil(extent / tiles[name])
    width = math.ceil(extent / trips)
    return tiles | {name: width} if width != tiles[name] else None


def middle_panel(extent, lanes):
    """An aligned midpoint on the logarithmic interval from one panel to the domain."""
    grain = 2 * lanes
    if extent < grain or extent % lanes:
        return None
    # Units of one panel; round the geometric mean to the nearest panel.
    units = (math.isqrt(4 * grain * extent) + grain) // (2 * grain)
    width = units * grain
    return width if grain < width < extent else None


def generate(specs, tensors, fixed, resources, *, limit=16):
    from .logical_tiles import rank
    if not specs:
        return [dict(tiles={})]
    shapes = {name: value.shape for name, value in tensors.items()}
    itemsize = max((value.dtype.itemsize for value in tensors.values()), default=4)
    lanes = max(1, (resources.target.sme_bits or resources.target.sve_bits or 128)
                // (8 * max(4, itemsize)))
    options = dict(lanes=lanes, workers=resources.workers,
                   cache_bytes=resources.cache_bytes or (256 << 10), itemsize=itemsize)
    ranked = rank(specs, shapes, fixed=fixed, **options)
    if len(fixed) == len(specs):
        return ranked
    result, seen = [], set()

    def add(tiles, reason):
        key = tuple(tiles[name] for name in specs)
        if key in seen or len(result) >= limit:
            return
        seen.add(key)
        row = rank(specs, shapes, fixed=tiles, **options)[0]
        result.append(dict(row, origin=reason))

    # Keep the incumbent geometry and its nearest competing working sets.
    anchor = ranked[0]['tiles']
    reductions = [n for n, s in specs.items() if s.kind == 'reduction' and n not in fixed]
    parallels = [n for n, s in specs.items() if s.kind == 'parallel' and n not in fixed]
    add(anchor, 'geometric')
    if parallels:
        name, = parallels
        spec = specs[name]
        if 0 < shapes[spec.tensor][spec.axis] <= lanes:
            add(anchor | {name: lanes}, 'short-parallel')
    compact = compact_reduction(anchor, specs, tensors, fixed, resources)
    if compact is not None:
        add(compact, 'equal-trip-compact')
        if parallels and reductions:
            row_axis, = parallels
            key_axis, = reductions
            row_spec, key_spec = specs[row_axis], specs[key_axis]
            rows = shapes[row_spec.tensor][row_spec.axis]
            depth = shapes[key_spec.tensor][key_spec.axis]
            if (0 < depth < anchor[key_axis] and rows > 0
                    and depth % lanes == 0 and rows % lanes == 0):
                whole = compact | {row_axis: rows}
                cost = rank(specs, shapes, fixed=whole, **options)[0]
                if (cost['working_set_bytes'] <= options['cache_bytes'] // 2
                        and cost['compute_tasks'] >= resources.workers):
                    add(whole, 'resident-unpadded-domain')
    if parallels and reductions and resources.target.sme_bits:
        row, key = parallels[0], reductions[0]
        extent = shapes[specs[row].tensor][specs[row].axis]
        depth = shapes[specs[key].tensor][specs[key].axis]
        if depth % lanes and min(extent, depth) > 2 * lanes:
            # Split both axes into two aligned panels, including their final tails.
            def half(size):
                return ((size + 2 * lanes - 1) // (2 * lanes)) * lanes
            rows, keys = half(extent), half(depth)
            # The intermediate alone must fit before we consider tracing this tile.
            if rows * keys * max(4, itemsize) <= options['cache_bytes']:
                add(anchor | {row: rows, key: keys}, 'joint-tail-panels')
    for row in ranked[1:4]:
        add(row['tiles'], 'geometric')
    if reductions:
        name, = reductions
        spec = specs[name]
        extent = shapes[spec.tensor][spec.axis]
        if extent:
            full = tuple(dict.fromkeys((extent, math.ceil(extent / (2 * lanes)) * 2 * lanes)))
            for width in full:
                if parallels:
                    parallel, = parallels
                    for rows in (2 * lanes, 4 * lanes):
                        add(anchor | {name: width, parallel: rows}, 'complete-reduction')
                else:
                    add(anchor | {name: width}, 'complete-reduction')
            for row in ranked[:4]:
                compact = compact_reduction(row['tiles'], specs, tensors, fixed, resources)
                if compact is not None:
                    add(compact, 'equal-trip-compact')
    if parallels and reductions and resources.target.sme_bits:
        parallel, = parallels
        reduction, = reductions
        rows, keys = specs[parallel], specs[reduction]
        width = middle_panel(shapes[rows.tensor][rows.axis], lanes)
        depth = shapes[keys.tensor][keys.axis]
        if width and depth and depth % lanes == 0:
            add(anchor | {parallel: width, reduction: depth}, 'middle-complete-panel')
    # Explore both axes rather than spending the rest of the budget on near
    # duplicates of the geometric winner. This is not a latency ranking.
    remaining = [row for row in ranked if tuple(row['tiles'][n] for n in specs) not in seen]
    while remaining and len(result) < limit:
        def distance(row):
            return min(sum(abs(math.log2(row['tiles'][n] / kept['tiles'][n]))
                           for n in specs) for kept in result)
        row = max(remaining, key=distance)
        remaining.remove(row)
        add(row['tiles'], 'geometry-diversity')
    return result
