"""Cheap conservative vector execution bounds for tile selection."""
from .lowered_work import Count, count_operations, _grid_programs


def analysis_budget(block):
    pending = list(block)
    nodes = 0
    while pending:
        nodes += 1
        if nodes >= 50000:
            return 100000
        pending.extend(pending.pop().body)
    return max(20000, 2 * nodes)


def grid_execution_bounds(compiler, graph, schedule, composition, shared, target, backend, grid):
    totals = {}; reports = []; unknown = False
    stages = _grid_programs(compiler, graph, schedule, composition, shared, target, backend, grid, emission=True)
    from .candidate_storage import access_windows
    from .candidate_cost import SCALAR_OPS
    for role, program, invocations, iteration_extent, domain in stages:
        if not invocations:
            continue
        inputs = {}
        for index, node in enumerate(program.kernel.inputs):
            name = node.attr('name')
            if name == '_aks_shared_iteration' and iteration_extent:
                inputs[index] = (0, iteration_extent - 1)
            elif name.startswith('_aks_grid_id_'):
                axis = int(name.rsplit('_', 1)[1])
                if axis < len(grid) and grid[axis] > 0:
                    inputs[index] = (0, grid[axis] - 1)
        vector_bytes=max(target.sve_bits or 0,target.sme_bits or 0)//8
        instructions = (*program.setup, *program.body)
        counted = count_operations(
            instructions, scalar_inputs=inputs, max_nodes=analysis_budget(instructions),
            _partition_loops=False, _correlated_loops=False,
            _workspace=(program.workspace_bytes,vector_bytes) if vector_bytes else None,
            count_key=lambda ins: ins.op if ins.op.startswith('arm_') or ins.op in SCALAR_OPS else None)
        reports.append(dict(role=role, invocations=invocations,
                            storage_access=access_windows(program), **counted))
        if counted['operations'] is None:
            unknown = True
            continue
        reports[-1]['operations'] = {name: dict(lower=value['lower'] * invocations,
            upper=None if value['upper'] is None else value['upper'] * invocations)
            for name, value in counted['operations'].items()}
        for name, value in counted['operations'].items():
            previous = totals.get(name, Count())
            totals[name] = previous.add(Count(value['lower'], value['upper']).scale(invocations, invocations))
    return dict(operations=None if unknown else {name: dict(lower=value.lower, upper=value.upper)
                            for name, value in sorted(totals.items())},
                stages=reports, scope='bounded-vector-execution',
                frontier='emission-ir-v1', backend=backend, count_scope='arm-and-runtime-control')
