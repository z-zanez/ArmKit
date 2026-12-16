"""Balance independent rows across workers while bounding a live matrix intermediate."""
from math import prod

from .control_flow import loop_key, loop_region
from .grid_context import grid_scope
from .logical_tiles import rank
from .source_tile_work import source_cost


def _ceil(n, d):
    return (n + d - 1) // d


def _has_product_operand(graph):
    """A materialized product reaches a matrix input through layout-only operations."""
    origins = set()
    loops = set()
    for node in graph.nodes:
        if node.op in ('matmul', 'batched_matmul'):
            if any(arg in origins for arg in node.args):
                return True
            origins.add(node)
        elif node.op in ('reshape', 'transpose', 'broadcast_to') and node.args[0] in origins:
            origins.add(node)
        elif node.op == 'after' and node.args[1] in origins:
            origins.add(node)
        elif node.op == 'loop_result' and loop_key(node) not in loops:
            loops.add(loop_key(node))
            if _has_product_operand(loop_region(node)):
                return True
    return False


def balanced_panel(rows, depth, anchor_row, anchor_key, grid, workers, lanes):
    groups = prod(grid[1:])
    if (workers < 2 or not groups or workers % groups or grid[0] != _ceil(rows, anchor_row)
            or prod(grid) <= workers or anchor_key < depth or depth <= 2 * lanes):
        return None
    # Give each independent group its share of the team in a single wave.
    blocks = workers // groups
    row = _ceil(rows, blocks * lanes) * lanes
    key = _ceil(depth, 2 * lanes) * lanes
    if row <= anchor_row or key >= anchor_key:
        return None
    return row, key


def select(entry, bound, specs, automatic, anchor, tensors, trace, work, observed):
    axes = {specs[name].kind: name for name in automatic}
    if set(axes) != {'parallel', 'reduction'} or len(work['matrices']) < 2:
        return None
    if any(m.get('dtype', 'f32') != 'f32' for m in work['matrices']):
        return None
    row, key = axes['parallel'], axes['reduction']
    rows, depth = (tensors[specs[n].tensor].shape[specs[n].axis] for n in (row, key))
    _, grid, traced = trace
    if not grid or traced[1] != ('none', ()):
        return None
    resources = entry.function.resources
    lanes = resources.target.sme_bits // 32
    panel = balanced_panel(rows, depth, anchor[row], anchor[key], grid, resources.workers, lanes)
    if panel is None or not _has_product_operand(traced[0]):
        return None
    tiles = anchor | {row: panel[0], key: panel[1]}
    shapes = {name: value.shape for name, value in tensors.items()}
    geometry = rank(specs, shapes, fixed=tiles, lanes=lanes, workers=resources.workers,
                    cache_bytes=resources.cache_bytes, itemsize=max(v.dtype.itemsize for v in tensors.values()))[0]
    if not geometry['cache_fit']:
        return None
    selected = bound.signature.bind(*bound.args, **bound.kwargs)
    selected.arguments.update(tiles)
    args, _, schema = entry.function._bind_artifact(selected.args, selected.kwargs)
    target = entry._resolve(schema)
    observed.append((tuple(tiles.items()), target))
    if target != (_ceil(rows, panel[0]), *grid[1:]):
        return None
    with grid_scope(target):
        graph, result = entry.function._trace_bound(args)
    if result != traced[1] or not _has_product_operand(graph):
        return None
    other = source_cost(graph, target)
    before, after = work['counts'], other['counts']
    old_tasks, new_tasks = prod(grid), prod(target)
    old_waves = _ceil(old_tasks, resources.workers)
    # Cross-multiply FMAs per task times the number of waves. Padding may
    # increase total work while still preserving the busiest worker's bound.
    if (len(other['matrices']) != len(work['matrices'])
            or any(m.get('dtype', 'f32') != 'f32' for m in other['matrices'])
            or after['matrix_fmas'] * old_tasks > before['matrix_fmas'] * old_waves * new_tasks
            or after.get('memory_read_capacity_bytes', 0) >= before.get('memory_read_capacity_bytes', 0)):
        return None
    return dict(tiles=tiles, reason='balanced-matrix-intermediate', working_set_bytes=geometry['working_set_bytes'])
