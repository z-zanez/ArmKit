"""Compiler-owned multi-domain descriptors for the native Tensor entry."""
import ctypes
import math

from .access import input_accesses, validate_access_metadata
from .assertions import assertion_messages


def shared_tensor_spec(compiled, pool):
    from .grid_shared_launch import require_shared_runtime
    shared = compiled._shared
    require_shared_runtime(pool)
    if not hasattr(pool._handle, 'aks_pool_run_graph_sequence_bound'):
        raise NotImplementedError('native shared grids require bound graph sequences')
    for binary in shared.binaries:
        binary._check_target(pool.target)
    spec = shared_template_plan(compiled.kernel, compiled.grid, shared.lowering,
        shared.binaries, workers=len(pool.cpus), workspace_bytes=compiled.workspace_bytes)
    pointer = lambda function: ctypes.cast(function, ctypes.c_void_p).value
    for group in spec['shared_domains']:
        for stage in group['stages']:
            stage['function'] = pointer(shared.binaries[stage.pop('stage')]._call)
    spec.update(owner=compiled.function, pool=pool._pointer.value)
    if shared.domain is not None:
        spec['domain_adapter'] = pointer(shared.domain._call)
    for name in ('aks_grid_create', 'aks_grid_create_slots', 'aks_graph_destroy',
                 'aks_graph_sequence_create', 'aks_graph_sequence_destroy', 'aks_pool_run_graph_sequence_bound'):
        spec[name] = pointer(getattr(pool._handle, name))
    return spec


def shared_template_plan(kernel, grid, plan, binaries, *, workers, workspace_bytes):
    """Address-independent domain wiring shared by live and offline deployment.

    Only the preparation/compute templates are retained, never one task per
    grid element. Each stage index refers to its already-compiled artifact.
    """
    from .grid_tensor_plan import _contract
    from .grid_memory import prove_grid_shape
    prove_grid_shape(kernel, grid)
    if tuple(plan.grid) != tuple(grid) or len(binaries) != len(plan.preparations) + 1:
        raise ValueError('shared grid template differs from lowering')
    if type(workers) is not int or workers <= 0:
        raise ValueError('shared grid template requires a positive worker budget')
    if workspace_bytes != plan.resources(workers)['workspace_bytes']:
        raise ValueError('shared grid workspace differs from worker budget')
    shared_extent = (plan.shared_bytes + 63) // 64 * 64
    ordinary = tuple(n for n in kernel.inputs if not n.attr('name').startswith('_aks_grid_id_'))
    names = {n.attr('name'): i for i, n in enumerate(ordinary)}
    modes = {a.name: a for a in input_accesses(kernel)}
    inputs = [_contract(n) for n in ordinary]
    for n, contract in zip(ordinary, inputs):
        access = modes[n.attr('name')]
        if access.reference:
            contract.update(reference=True, read=access.read, write=access.write)
    domains = {}

    def stage(index, program, binary, read=None):
        validate_access_metadata(program.kernel, binary.metadata['metadata'])
        bindings = []
        for node in program.kernel.inputs:
            name = node.attr('name')
            if name == '_aks_unused_operand':
                bindings.append(['unused', len(node.shape)])
            elif name == '_aks_shared_iteration':
                bindings.append(['coordinate', len(read.axes)])
            elif name.startswith('_aks_grid_id_'):
                axis = int(name.rsplit('_', 1)[1])
                bindings.append(['coordinate', axis if read is None else read.axes.index(axis)])
            else:
                bindings.append(['input', names[name]])
        if read is None:
            bindings.append(['shared', 0])
        return dict(stage=index, bindings=bindings,
            outputs=list(range(len(kernel.outputs))) if read is None else [-1] * len(program.kernel.outputs),
            workspace_offset=(plan.domain_bytes or shared_extent) if read is None else read.base,
            workspace_step=plan.private_stride if read is None else read.bytes,
            workspace_bytes=binary.workspace_bytes,
            output_strides=binary.metadata['metadata'].get('abi', 2) == 3,
            assertions=assertion_messages(program.kernel), target=binary.metadata['metadata'].get('target') or {})

    for index, (read, program, binary) in enumerate(zip(plan.reads, plan.preparations, binaries)):
        domains.setdefault(read.grid, []).append(stage(index, program, binary, read))
    groups = [dict(shape=list(shape), slots=0, stages=stages) for shape, stages in domains.items()]
    count = plan.domain_count if plan.domain_axes else math.prod(grid)
    groups.append(dict(shape=list(grid), slots=min(count, workers),
                       stages=[stage(len(binaries)-1, plan.computation, binaries[-1])]))
    if plan.exclusive_storage:
        from .grid_exclusive_storage import validate
        validate(plan)
        computation_inputs = plan.computation.kernel.inputs
        stages = [item for group in groups[:-1] for item in group['stages']]
        for item, guard in zip(stages, plan.preparation_guards):
            if guard is None:
                continue
            clauses = []
            for clause in guard:
                terms = []
                for index, value in clause:
                    node = computation_inputs[index]
                    name = node.attr('name')
                    if (name not in names or node.shape or node.dtype.value != 'bool'
                            or modes[name].write):
                        raise ValueError('exclusive preparation requires immutable scalar Boolean inputs')
                    terms.append([names[name], value])
                clauses.append(terms)
            item['preparation_guard'] = clauses
    spec = dict(grid=True, grid_shape=list(grid), inputs=inputs,
                outputs=[_contract(n, grid) for n in kernel.outputs],
                shared_domains=groups, shared_extent=shared_extent,
                workspace=workspace_bytes)
    if plan.domain_axes:
        spec.update(domain_axes=list(plan.domain_axes),
                    shared_extent=plan.domain_bytes, domain_stride=plan.private_stride)
        if plan.domain_partition:
            spec['domain_partition'] = list(plan.domain_partition)
        if plan.transient_prefix:
            spec['transient_prefix'] = True
        for read in plan.reads:
            for group in groups[:-1]:
                if tuple(group['shape']) == read.grid:
                    group['local_programs'] = math.prod(n for axis, n in zip(
                        (*read.axes, *((-1,) if read.iteration else ())), read.grid) if axis not in plan.domain_axes)
    return spec
