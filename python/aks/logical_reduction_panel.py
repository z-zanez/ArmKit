"""Cache-sized reduction panels for single-contraction grids on LX2."""
from math import prod

from .control_flow import loop_key, loop_region
from .grid_context import grid_scope
from .logical_tile_plans import inspect_resources
from .source_memory import memory_shape
from .source_tile_work import source_cost, work_score


def _panel_loop(kernel):
    loops = {loop_key(n): n for n in kernel.nodes if n.op == 'loop_result'}
    if len(loops) != 1 or any(n.op in ('conditional_result', 'while_result') for n in kernel.nodes):
        return None
    body = loop_region(next(iter(loops.values())))
    if any(n.op in ('loop_result', 'conditional_result', 'while_result') for n in body.nodes):
        return None
    return body


def _loop_contraction(kernel, rows, width):
    body = _panel_loop(kernel)
    if body is None:
        return False
    products = [n for n in body.nodes if n.op in ('matmul', 'batched_matmul')]
    return len(products) == 1 and products[0].args[0].shape == (rows, width)


def _panel_widths(depth, current, rows, columns, resources):
    cache = resources.cache_bytes
    if (rows + columns) * depth * 2 <= cache:
        yield depth
    if depth <= current:
        return
    lanes = resources.target.sme_bits // 32
    # Reserve a quarter of private L2 for the score and observable panels
    # and their prepared copies. Lowering verifies the actual allocation.
    bytes_per_state = 2 * (4 * rows + 2 * columns)
    capacity = cache // (4 * bytes_per_state * lanes) * lanes
    if capacity <= current or capacity >= depth:
        return
    trips = (depth + capacity - 1) // capacity
    panel = (depth + trips * lanes - 1) // (trips * lanes) * lanes
    if current < panel < depth and trips < (depth + current - 1) // current:
        yield panel


def _invariant_read_bytes(graph):
    """Capacity outside the single, uniformly shaped reduction loop, per grid task."""
    if _panel_loop(graph) is None:
        return None
    return sum(prod(memory_shape(n.args[2:])) * n.args[1].dtype.itemsize
               for n in graph.nodes if n.op == 'memory_read')


def select(entry, bound, specs, automatic, tiles, tensors, trace, profile, observed):
    fn = entry.function
    resources = fn.resources
    keys = [name for name in automatic if specs[name].kind == 'reduction']
    if fn.backend != 'llvm' or len(keys) != 1 or len(profile['matrices']) != 1:
        return None
    key = keys[0]
    depth = tensors[specs[key].tensor].shape[specs[key].axis]
    mat = profile['matrices'][0]
    rows, columns, width = mat['shape']
    _, grid, traced = trace
    tasks = prod(grid)
    if (not tasks or depth == width or width != tiles[key] or mat.get('dtype') != 'bf16'
            or not depth
            or not _loop_contraction(traced[0], rows, width)):
        return None
    for panel in _panel_widths(depth, width, rows, columns, resources):
        alternative = tiles | {key: panel}
        result = _inspect(entry, bound, alternative, observed, profile, grid,
                          rows, columns, depth, panel)
        if result is not None:
            return result
    return None


def _inspect(entry, bound, alternative, observed, profile, grid, rows, columns, depth, panel):
    fn = entry.function
    resources = fn.resources
    tasks = prod(grid)
    trips = (depth + panel - 1) // panel
    selected = bound.signature.bind(*bound.args, **bound.kwargs)
    selected.arguments.update(alternative)
    args, _, schema = fn._bind_artifact(selected.args, selected.kwargs)
    other_grid = entry._resolve(schema)
    observed.append((tuple(alternative.items()), other_grid))
    if other_grid != grid:
        return None
    with grid_scope(grid):
        other = fn._trace_bound(args)
    work = source_cost(other[0], grid)
    matrices = work['matrices']
    if (len(matrices) != 1 or tuple(matrices[0]['shape']) != (rows, columns, panel)
            or matrices[0].get('dtype') != 'bf16' or matrices[0]['invocations'] != tasks * trips):
        return None
    old, new = profile['counts'], work['counts']
    reads = new.get('memory_read_capacity_bytes', 0)
    writes = new.get('memory_write_capacity_bytes', 0)
    if (not reads or not writes or new.get('loop_iterations') != tasks * trips
            or writes != old.get('memory_write_capacity_bytes')
            or new['tensor_elements_float'] >= old['tensor_elements_float']):
        return None
    previous_trips = profile['matrices'][0]['invocations'] // tasks
    fixed_reads = 0
    if trips == 1:
        if (reads > old.get('memory_read_capacity_bytes', 0) or new['matrix_fmas'] > old['matrix_fmas']
                or new.get('tensor_elements_integer', 0) > old.get('tensor_elements_integer', 0)):
            return None
    else:
        lanes = resources.target.sme_bits // 32
        fixed_reads = _invariant_read_bytes(other[0])
        if (trips >= previous_trips or fixed_reads is None or reads < fixed_reads * tasks
                or work_score(work, lanes) >= work_score(profile, lanes)):
            return None
    streamed_reads = reads - fixed_reads * tasks
    io_bytes = fixed_reads + (streamed_reads + writes * trips + tasks * trips - 1) // (tasks * trips)
    if io_bytes > resources.cache_bytes:
        return None
    plan = inspect_resources(fn, args, grid, _traced=other)
    workspace = plan['active_worker_workspace_bytes']
    if (plan['preparation'] or tuple(plan['physical_grid']) != tuple(grid)
            or workspace + io_bytes > resources.cache_bytes):
        return None
    result = dict(tiles=alternative, worker_workspace_bytes=workspace, previous_trips=previous_trips)
    if trips == 1:
        return dict(result, reason='resident-contraction-reduction', task_io_capacity_bytes=io_bytes)
    return dict(result, reason='cache-sized-contraction-reduction', panel_io_capacity_bytes=io_bytes,
                invariant_read_capacity_bytes=fixed_reads, reduction_trips=trips)
