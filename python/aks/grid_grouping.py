"""Fuse independent grid programs under a shared read-only matrix loop."""

from dataclasses import replace
import math
from typing import NamedTuple

from .access import input_accesses
from .assertions import after
from .control_flow import for_loop, loop_key, loop_region
from .grid_memory import prove_grid_shape
from .ir import Kernel, as_tensor
from .source_memory import memory_token


class ProgramGrouping(NamedTuple):
    kernel: object
    grid: tuple
    column_exports: bool
    resident_products: bool = False


def group_programs(kernel, grid, width):
    """Return a legal grouped graph, physical grid and read-sharing statistics."""
    if (type(width) is not int or width < 2 or not grid or grid[0] % width
            or not math.prod(grid) or len(kernel.outputs) != 1):
        return None
    if any(a.read and a.write for a in input_accesses(kernel)):
        return None
    if any(n.op.startswith('atomic_') or (n.op.startswith('memory_') and n.op not in {
            'memory_read', 'memory_write', 'memory_token', 'memory_anchor'}) or n.op in {
            'assertion', 'while_result', 'conditional_result'} for n in kernel.semantic_nodes):
        return None
    loops = {loop_key(n): n for n in kernel.nodes if n.op == 'loop_result'}
    if len(loops) != 1:
        return None
    leader = next(iter(loops.values()))
    body = loop_region(leader)
    if any(n.op in {'loop_result', 'memory_write'} for n in body.semantic_nodes):
        return None
    if not any(n.op in {'matmul', 'batched_matmul'} for n in body.nodes):
        return None
    pending, seen = list(leader.args), set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op == 'memory_write':
            return None
        pending.extend(node.args)
    coordinate = next((n for n in kernel.inputs if n.attr('name') == '_aks_grid_id_0'), None)
    if coordinate is None:
        return None
    prove_grid_shape(kernel, grid)
    interned = {}

    def intern(node):
        key = node.op, node.type, node.args, node.attrs
        return interned.setdefault(key, node)

    prefix = coordinate * width
    maps = [{n: n for n in kernel.inputs} for _ in range(width)]
    for lane, mapping in enumerate(maps):
        mapping[coordinate] = prefix + lane

    def copy(node, mapping):
        if node not in mapping:
            if node.op == 'loop_result':
                raise ValueError('loop result was not replaced')
            mapping[node] = intern(replace(node, args=tuple(copy(a, mapping) for a in node.args)))
        return mapping[node]

    trip_counts = [copy(leader.args[0], mapping) for mapping in maps]
    values = {}

    def value_form(node):
        if node not in values:
            if node.op == 'after':
                result = value_form(node.args[1])
            elif node.op in {'memory_token', 'memory_anchor'}:
                result = intern(as_tensor(0, 'i32'))
            elif node.op in {'input', 'buffer_input'}:
                result = node
            else:
                result = intern(replace(node, args=tuple(value_form(a) for a in node.args)))
            values[node] = result
        return values[node]

    equivalent_counts = [value_form(node) for node in trip_counts]
    if any(n is not equivalent_counts[0] for n in equivalent_counts):
        return None
    # Ignore token wrappers only for equality; retain their error dependencies.
    combined_count = trip_counts[0]
    for other in trip_counts[1:]:
        combined_count = after(other, combined_count)
    count = leader.attr('state_count')
    initial = tuple(copy(n, mapping) for mapping in maps for n in leader.args[1:count+1])
    lane_captures = [tuple(copy(n, mapping) for n in leader.args[count+1:]) for mapping in maps]
    captures = tuple(dict.fromkeys(n for lane in lane_captures for n in lane))
    positions = {n: i for i, n in enumerate(captures)}
    statistics = {}

    def fused(iteration, *parameters):
        states, actual = parameters[:width*count], parameters[width*count:]
        common, outputs, reads = {}, [], {}
        zero = as_tensor(0, 'i32')
        for lane in range(width):
            bindings = dict(iteration=iteration)
            bindings.update((f'state_{i}', n) for i, n in enumerate(states[lane*count:(lane+1)*count]))
            bindings.update((f'capture_{i}', actual[positions[n]]) for i, n in enumerate(lane_captures[lane]))
            mapping = {}
            for node in body.nodes:
                if node.op in {'input', 'buffer_input'}:
                    value = bindings[node.attr('name')]
                elif node.op in {'memory_token', 'memory_anchor'}:
                    value = zero
                elif node.op == 'after':
                    value = mapping[node.args[1]]
                else:
                    args = tuple(mapping[a] for a in node.args)
                    if node.op == 'memory_read':
                        args = (zero, *args[1:])
                    value = replace(node, args=args)
                    key = value.op, value.type, value.args, value.attrs
                    value = common.setdefault(key, value)
                    if node.op == 'memory_read':
                        reads.setdefault(value, None)
                mapping[node] = value
            outputs.extend(mapping[n] for n in body.outputs)
        # Even unused reads retain bounds checks; zero-trip loops execute none.
        effect = zero
        for read in reads:
            effect = after(effect, memory_token(read))
        outputs = [after(effect, output) for output in outputs]
        graph = Kernel('fused_body', outputs)
        statistics.update(original_reads=sum(n.op == 'memory_read' for n in body.nodes)*width,
                          fused_reads=sum(n.op == 'memory_read' for n in graph.nodes))
        return tuple(outputs)

    results = for_loop(combined_count, initial, fused, captures=captures)
    if statistics['fused_reads'] >= statistics['original_reads']:
        return None
    outputs = []
    for lane, mapping in enumerate(maps):
        mapping.update((n, results[lane*count+n.attr('output_index')])
                       for n in kernel.nodes if n.op == 'loop_result')
        outputs.append(copy(kernel.outputs[0], mapping))
    final = outputs[0]
    for output in outputs[1:]:
        final = after(final, output)
    combined = Kernel(kernel.name, final, locations=kernel.locations)
    reduced = (grid[0]//width, *grid[1:])
    prove_grid_shape(combined, reduced)
    return combined, reduced, statistics


def candidate_widths(grid, workers):
    """Keep four scheduling waves; bound straight-line code expansion to eight."""
    return tuple(width for width in (8, 4, 2)
                 if grid and grid[0] >= width
                 and ((grid[0] + width - 1) // width * width - grid[0]) * 8 <= grid[0]
                 and (grid[0] + width - 1) // width * math.prod(grid[1:]) >= 4 * workers)


def read_bytes(kernel):
    """Conservative source-line allowance beyond the lowered private scratch."""
    sizes = []
    for node in kernel.semantic_nodes:
        if node.op == 'memory_read':
            if any(type(d) is not int or d < 0 for d in node.shape):
                return None
            sizes.append(math.prod(node.shape) * node.dtype.itemsize)
    return sum(sizes)


def select_group(kernel, grid, *, workers, cache_bytes, inspect):
    from .block_resources import working_set_fits
    if workers < 1 or cache_bytes is None or cache_bytes <= 0:
        return kernel, grid
    for width in candidate_widths(grid, workers):
        try:
            candidate = group_programs(kernel, grid, width)
        except (ValueError, NotImplementedError):
            continue
        if candidate is None:
            continue
        combined, reduced, _ = candidate
        source_bytes = read_bytes(combined)
        if source_bytes is None:
            continue
        try:
            scratch = inspect(combined)
        except (ValueError, NotImplementedError):
            continue
        # Leave a quarter of private L2 for code, stack and other runtime state.
        if working_set_fits(scratch, source_bytes, cache_bytes):
            return combined, reduced
    return kernel, grid


def plan_programs(kernel, grid, compiler, target, backend, *, workers, cache_bytes,
                  policy=None, allow_host_queries=False, planning_budget=None, storage=None,
                  shared_runtime=True):
    """Plan row aggregation and sharing without compiling or owning workers.

    The launch compiler and logical-tile inspection must use this same decision,
    including lowered expression work, rather than compare a different graph.
    """
    if not cache_bytes or 'sme' not in target.features or not candidate_widths(grid, workers):
        return ProgramGrouping(kernel, grid, False)
    from .grouping_recipe import key_for, rebuild
    cache = getattr(compiler, '_grouping_recipes', None)
    key = None if cache is None or allow_host_queries else key_for(
        compiler, kernel, grid, target, backend, workers, cache_bytes,
        policy, planning_budget, storage, shared_runtime)
    recipe = cache.get(key) if key is not None else None
    if recipe is not None:
        result = rebuild(kernel, grid, recipe)
        if result is not None:
            return result
    selected = _select_programs(kernel, grid, compiler, target, backend, workers=workers,
        cache_bytes=cache_bytes, policy=policy, allow_host_queries=allow_host_queries,
        planning_budget=planning_budget, storage=storage, shared_runtime=shared_runtime)
    if key is not None:
        widths = ((1,) if selected.kernel is kernel else
                  tuple(w for w in candidate_widths(grid, workers)
                        if (grid[0] + w - 1) // w == selected.grid[0]))
        if len(widths) == 1:
            cache.remember(key, (widths[0], selected.column_exports, selected.resident_products,
                                 selected.kernel.digest))
    return selected


def _select_programs(kernel, grid, compiler, target, backend, *, workers, cache_bytes,
                     policy, allow_host_queries, planning_budget, storage, shared_runtime):
    from .compilation_reuse import arm_program
    from .grid_rows import select_rows
    from .compiler_pipeline import plan_source
    from .layout_work import summarize, prefer
    work = {}
    def finish(choice):
        if not shared_runtime:
            return ProgramGrouping(*choice)
        from .resident_grid_choice import select
        return select(kernel, grid, ProgramGrouping(*choice), compiler, target, backend, workers=workers,
            cache_bytes=cache_bytes, policy=policy, allow_host_queries=allow_host_queries,
            planning_budget=planning_budget, storage=storage)
    def inspect(graph, column_exports=False):
        schedule, composition = plan_source(graph, compiler, target, backend,
            None, task_grid=True, policy=policy, column_exports=column_exports,
            allow_host_queries=allow_host_queries)
        if composition is not None:
            work[graph.digest, column_exports] = None
            return composition.workspace_bytes
        estimate = compiler.inspect(graph, backend=backend, target=target, schedule=schedule)
        program = arm_program(compiler, graph, backend, schedule, target)
        work[graph.digest, column_exports] = summarize(program, graph)
        return estimate.workspace_bytes
    rows = select_rows(kernel, grid, workers=workers, cache_bytes=cache_bytes,
                       inspect=lambda graph: inspect(graph, True))
    if rows is None:
        return finish((*select_group(kernel, grid, workers=workers, cache_bytes=cache_bytes,
                                     inspect=inspect), False))
    before = work.get((rows[0].digest, True))
    if before is not None and any(before['repeated'].values()):
        alternative = select_group(kernel, grid, workers=workers, cache_bytes=cache_bytes,
                                   inspect=inspect)
        if prefer(before, work.get((alternative[0].digest, False)), rows[1], alternative[1]):
            return finish((*alternative, False))
    return finish((*rows, True))


def compile_grouped(function, bound, schema, grid, *, artifact=False, planning_budget=None):
    """Plan from logical coordinates; cache only graph and host resource metadata."""
    from .block_resources import worker_cache_bytes
    from .compilation_reuse import compilation_scope
    from .runtime import Compiler
    from .target import Target
    import os

    policy = getattr(function, 'policy', None)
    if (function.schedule is not None
            or (policy is not None and policy.reuse != 'auto')):
        return None
    resources = getattr(function, 'resources', None)
    if resources is None:
        if artifact or not hasattr(os, 'sched_getaffinity'):
            return None
        target = function.target or (function.pool.target if function.pool is not None else Target.host())
        cpus = tuple(function.pool.cpus) if function.pool is not None else tuple(sorted(os.sched_getaffinity(0)))
        workers = len(cpus)
        if not candidate_widths(grid, workers) or target != Target.host():
            return None
        cache_bytes = worker_cache_bytes(tuple(sorted(cpus))) if cpus else None
    else:
        target, workers, cache_bytes = resources.target, resources.workers, resources.cache_bytes
    if 'sme' not in target.features or not workers or not candidate_widths(grid, workers):
        return None
    if cache_bytes is None:
        return None
    compile_bound = function._compile_artifact_bound if artifact else function._compile_bound
    trace_key, traced, fresh = function._trace_specialization(bound, schema)
    kernel, output_schema, source_key = traced
    if output_schema != ('none', ()):
        core = compile_bound(bound, schema, task_grid=True, traced=(kernel, output_schema))
        if fresh:
            function._remember_trace(trace_key, traced)
        return core, grid, False, False
    if function.compiler is None:
        function.compiler = Compiler()
    compiler = function.compiler
    from .grid_budget import GridStorage, pool_storage
    pool = getattr(function, 'pool', None)
    storage = pool_storage(pool) if pool is not None and not artifact else GridStorage(True, workers, True)
    storage = GridStorage(storage.bounded, workers, storage.slot_workspace)
    from .grid_shared_launch import supports_shared_runtime
    shared_runtime = pool is None or artifact or supports_shared_runtime(pool._handle)
    key = (kernel.digest, source_key, schema, grid, workers, cache_bytes,
           repr(target.to_dict()), repr(compiler.identity), function.backend, policy, 'block-dataflow-v1',
           planning_budget, storage, shared_runtime)
    plans = function._grid_plans
    selected = plans.get(key)
    with compilation_scope(compiler, max_entries=8, lowering=True):
        if selected is None:
            # Match logical-tile inspection when the execution domain is explicit.
            from contextlib import nullcontext
            from .resources import compilation_resources
            domain = nullcontext() if resources is None else compilation_resources(resources)
            with domain:
                selected = plan_programs(kernel, grid, compiler, target, function.backend,
                    workers=workers, cache_bytes=cache_bytes, policy=policy,
                    allow_host_queries=resources is None and not artifact,
                    planning_budget=planning_budget, storage=storage, shared_runtime=shared_runtime)
        combined, physical, row_aggregate, resident_products = selected
        core = compile_bound(bound, schema, task_grid=True, traced=(combined, output_schema),
                                       column_exports=row_aggregate)
    if fresh:
        function._remember_trace(trace_key, traced)
    plans[key] = selected
    plans.move_to_end(key)
    if len(plans) > 64:
        plans.popitem(last=False)
    return core, physical, row_aggregate, resident_products
