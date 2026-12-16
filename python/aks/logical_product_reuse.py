"""Select a larger output panel when a parallel grid repeats a matrix product."""
from math import prod

from .access import input_accesses
from .candidate_cost import extract
from .control_flow import loop_key, loop_region
from .grid_context import grid_scope
from .logical_tile_plans import _inspect_execution
from .source_tile_work import source_cost


def _row_dependencies(graph, bindings):
    depends = {}
    for node in graph.nodes:
        if node.op in ('input', 'buffer_input'):
            depends[node] = bindings.get(node.attr('name'), False)
        else:
            # Tokens order reads; the address, mask and fallback determine
            # the value. The caller excludes mutable inputs and body writes.
            args = node.args[1:] if node.op in ('after', 'memory_read') else node.args
            depends[node] = any(depends[arg] for arg in args)
    return depends


def repeated_product(graph):
    loops = {loop_key(n): n for n in graph.nodes if n.op == 'loop_result'}
    if len(loops) != 1:
        return False
    loop = next(iter(loops.values()))
    body = loop_region(loop)
    matrices = [n for n in body.nodes if n.op == 'matmul']
    if not matrices or any(n.op in ('memory_write', 'loop_result') for n in body.nodes):
        return False
    if any(n.op in ('conditional_result', 'while_result', 'assertion') or n.op.startswith('atomic_')
           for nodes in (graph.nodes, body.nodes) for n in nodes):
        return False
    outside = _row_dependencies(graph, {'_aks_grid_id_0': True})
    if outside[loop.args[0]]:
        return False
    states = loop.attr('state_count')
    bindings = {f'capture_{i}': outside[v] for i, v in enumerate(loop.args[states+1:])}
    state_names = tuple(f'state_{i}' for i in range(states))
    bindings.update(zip(state_names, (outside[v] for v in loop.args[1:states+1])))
    # A row-dependent update may reach another state only on a later iteration.
    while True:
        varying = _row_dependencies(body, bindings)
        if all(varying[node] for node in matrices):
            return False
        newly_varying = [name for name, output in zip(state_names, body.outputs)
                         if not bindings[name] and varying[output]]
        if not newly_varying:
            break
        bindings.update(dict.fromkeys(newly_varying, True))
    return not any(a.read and a.write for a in input_accesses(graph))


def select(entry, bound, specs, automatic, tiles, tensors, trace, work, observed):
    fn = entry.function
    axes = {specs[n].kind: n for n in automatic}
    if set(axes) != {'parallel', 'reduction'} or not work['matrices']:
        return None
    rows, keys = axes['parallel'], axes['reduction']
    extent, depth = (tensors[specs[n].tensor].shape[specs[n].axis] for n in (rows, keys))
    dtypes = {m.get('dtype', 'f32') for m in work['matrices']}
    if len(dtypes) != 1 or not dtypes <= {'f32', 'bf16'}:
        return None
    demand = 'compute:matrix_' + next(iter(dtypes))
    args, grid, traced = trace
    if (traced[1] != ('none', ()) or not grid or grid[0] < 2 or tiles[keys] < depth
            or grid[0] != (extent+tiles[rows]-1)//tiles[rows]
            or not fn.resources.cache_bytes
            or not repeated_product(traced[0])):
        return None
    alternative = tiles | {rows: extent, keys: depth}
    selected = bound.signature.bind(*bound.args, **bound.kwargs)
    selected.arguments.update(alternative)
    other_args, _, schema = fn._bind_artifact(selected.args, selected.kwargs)
    other_grid = entry._resolve(schema)
    observed.append((tuple(alternative.items()), other_grid))
    if tuple(other_grid) != (1, *grid[1:]):
        return None
    with grid_scope(other_grid):
        other = fn._trace_bound(other_args)
    profile = source_cost(other[0], other_grid)
    old, new = work['counts'], profile['counts']
    if (not repeated_product(other[0]) or new['matrix_fmas'] >= old['matrix_fmas']
            or new['memory_read_capacity_bytes'] > old['memory_read_capacity_bytes']):
        return None
    io = (new['memory_read_capacity_bytes'] + new['memory_write_capacity_bytes']) // prod(other_grid)
    if io >= fn.resources.cache_bytes:
        return None
    new_plan = _inspect_execution(fn, other_args, other_grid, _traced=other)
    if (new_plan['preparation'] or tuple(new_plan['physical_grid']) != tuple(other_grid)
            or new_plan['active_worker_workspace_bytes'] + io > fn.resources.cache_bytes):
        return None
    old_plan = _inspect_execution(fn, args, grid, _traced=traced)
    if old_plan['preparation'] or old_plan['physical_grid'][0] <= 1:
        return None
    before, after = extract(old_plan), extract(new_plan)
    prior = before.demands.get(demand, (None, None))[0]
    current = after.demands.get(demand, (None, None))[1]
    if before.unknown or after.unknown or prior is None or current is None or current >= prior:
        return None
    return dict(tiles=alternative, reason='avoid-repeated-projection',
                source_fmas_before=old['matrix_fmas'], source_fmas_after=new['matrix_fmas'],
                matrix_upper_after=current, matrix_lower_before=prior)
