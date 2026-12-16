"""Bound the arithmetic of matrix loops whose trip count follows a grid axis."""
from math import prod

from .control_flow import loop_key, loop_region
from .grid_context import grid_scope
from .grid_intervals import Bounds, evaluate


def coordinate_fmas(graph, grid):
    # Enumerate the independent output coordinate only. Other grid axes must
    # not affect the scalar bound; tensor data and nested regions stay unknown.
    if not grid or not 1 < grid[0] <= 128:
        return None
    work = 0
    varied = False
    seen = set()
    matrix_ops = {'matmul', 'batched_matmul'}
    def products(nodes):
        return sum(prod(n.shape) * n.args[0].shape[-1] for n in nodes if n.op in matrix_ops)
    work += products(graph.nodes) * grid[0]
    for n in graph.nodes:
        if n.op in ('conditional_result', 'while_result'):
            return None
        if n.op != 'loop_result' or loop_key(n) in seen:
            continue
        seen.add(loop_key(n))
        body = loop_region(n)
        if any(v.op in ('conditional_result', 'loop_result', 'while_result') for v in body.nodes):
            return None
        fmas = products(body.nodes)
        if not fmas:
            return None
        bound = n.args[0]
        # Build the scalar dependency slice once, independent of the dataflow
        # graph for the products themselves. Ignore value-preserving tokens.
        required, todo = set(), [bound]
        while todo:
            v = todo.pop()
            if v in required:
                continue
            required.add(v)
            if v.shape or len(required) > 96:
                return None
            if v.op == 'after':
                todo.append(v.args[1])
            elif v.op not in ('input', 'axis_extent', 'constant'):
                todo.extend(v.args)
        order = [v for v in graph.nodes if v in required]
        trips = []
        for i in range(grid[0]):
            values = {}
            for v in order:
                if v.op == 'input':
                    if v.attr('name') != '_aks_grid_id_0':
                        return None
                    span = Bounds(i, i)
                elif v.op == 'axis_extent':
                    size = v.args[0].shape[v.attr('axis')]
                    if type(size) is not int or not 0 <= size < 2**31:
                        return None
                    span = Bounds(size, size)
                elif v.op == 'after':
                    span = values[v.args[1]]
                else:
                    span = evaluate(v, [values[a] for a in v.args])
                if span is None or span.low != span.high:
                    return None
                values[v] = span
            trips.append(max(0, values[bound].low))
        varied |= min(trips) != max(trips)
        work += fmas * sum(trips)
    return work * prod(grid[1:]) if varied else None


def select(entry, bound, specs, automatic, baseline, tensors, trace, observed):
    axes = {specs[n].kind: n for n in automatic}
    resources = entry.function.resources
    if len(automatic) != 2 or set(axes) != {'parallel', 'reduction'} or not resources.cache_bytes:
        return None
    row, key = axes['parallel'], axes['reduction']
    rs, ks = specs[row], specs[key]
    a, b = tensors[rs.tensor], tensors[ks.tensor]
    m, n = a.shape[rs.axis], b.shape[ks.axis]
    feature = max(prod(a.shape[rs.axis+1:]), prod(b.shape[ks.axis+1:]))
    lanes = resources.target.sme_bits // 32
    if not lanes or not feature or not m or not n:
        return None
    # Reserve cache for packed operands and the other live stages. Square
    # panels limit padded work along a moving boundary as the grid advances.
    def footprint(s):
        return max(4, a.dtype.itemsize, b.dtype.itemsize) * (s*s + 4*s*feature)
    width = 2 * lanes
    limit = resources.cache_bytes // 3
    if footprint(width) > limit:
        return None
    while footprint(2 * width) <= limit:
        width *= 2
    _, grid, (graph, _) = trace
    if (baseline[row] <= width or baseline[key] < width or min(m,n) < 2*width
            or not grid or grid[0] != (m+baseline[row]-1)//baseline[row]):
        return None
    before = coordinate_fmas(graph, grid)
    if not before:
        return None
    tiles = {**baseline, row: width, key: width}
    selected = bound.signature.bind(*bound.args, **bound.kwargs)
    selected.arguments.update(tiles)
    args, _, schema = entry.function._bind_artifact(selected.args, selected.kwargs)
    new_grid = entry._resolve(schema)
    observed.append((tuple(tiles.items()), new_grid))
    if new_grid != ((m+width-1)//width, *grid[1:]):
        return None
    with grid_scope(new_grid):
        new_graph, _ = entry.function._trace_bound(args)
    after = coordinate_fmas(new_graph, new_grid)
    if not after or after >= before:
        return None
    return dict(tiles=tiles, reason='grid-dependent-loop-panels', source_fmas=after,
                previous_source_fmas=before, working_set_bytes=footprint(width))
