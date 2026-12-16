"""Bind compiler-owned grid wiring once for the native Tensor dispatcher."""

import ctypes
import json
import math
from types import SimpleNamespace

from .access import input_accesses, validate_access_metadata
from .assertions import assertion_messages
from .composition import _composition_bindings
from .graph import _plan_accesses
from .grid_memory import prove_grid_shape
from .tensor_metadata import _TensorView


def _view(root, shape, prefix=()):
    rank, leading = len(shape) + len(prefix), len(prefix)
    return dict(root=root, shape=list(shape), origin=[*prefix, *([0] * len(shape))],
                strides=[[int(i + leading == j) for j in range(rank)] for i in range(len(shape))])


def _contract(node, prefix=()):
    return dict(dtype=node.dtype.value, shape=list(prefix + node.shape))


def _dependencies(plan, children):
    """Reuse hazard analysis on metadata, including scratch/intermediate reuse."""
    def tensor(node, storage, offset=0):
        return _TensorView.contiguous(storage, node.shape, node.dtype.itemsize, offset)
    inputs = {n.attr('name'): tensor(n, 'input:' + n.attr('name')) for n in plan.kernel.inputs}
    roots = {i: tensor(plan.kernel.nodes[i], f'output:{i}') for i in set(plan.output_ids)}
    offsets, intermediate_bytes = plan.intermediate_layout
    intermediates = {i: tensor(plan.kernel.nodes[i], 'workspace', offset)
                     for i, offset in zip(plan.intermediate_ids, offsets)}
    arrays, destinations = _composition_bindings(plan, inputs, roots, intermediates)
    guards = []
    for child, values, outputs, offset in zip(children, arrays, destinations, plan.scratch_layout[0]):
        access = input_accesses(child.kernel)
        guards.append(SimpleNamespace(inputs=tuple(values[n.attr('name')] for n in child.kernel.inputs), outputs=outputs,
            reads=tuple(values[r.name] for r in access if r.read),
            writes=tuple(values[r.name] for r in access if r.write) + outputs,
            workspace=_TensorView.contiguous('workspace', (child.workspace_bytes,), 1, intermediate_bytes + offset)))
    def overlap(left, right):
        a, b = left.bounds(), right.bounds()
        return (left.storage == right.storage and left.size and right.size
                and a[0] < b[1] and b[0] < a[1])
    return _plan_accesses(guards, dependencies=plan.dependencies, overlap=overlap)


def grid_template(compiled):
    """Attach live handles to the same address-independent deployment template."""
    if getattr(compiled, '_shared', None) is not None:
        raise NotImplementedError('shared grids use the multi-domain Tensor specification')
    core = compiled.core
    composed = core.schedule is None
    children = core.executable.execution_children if composed else (core.executable,)
    plan = core.executable.plan if composed else None
    preparation = core.executable._preparation if composed else None
    if composed:
        spec = _cached_template(compiled, children,
            workspace_bytes=compiled.workspace_bytes, program_bytes=core.workspace_bytes,
            plan=plan, preparation=None if preparation is None else preparation.plan)
    else:
        spec = grid_template_plan(compiled.kernel, compiled.grid, children,
            workspace_bytes=compiled.workspace_bytes, program_bytes=core.workspace_bytes)
    for task in spec['tasks']:
        task['function'] = ctypes.cast(children[task.pop('stage')]._call, ctypes.c_void_p).value
    spec.update(owner=compiled.function, policy=1, pool=0, run=0)
    return spec


def _wire_snapshot(value):
    if type(value) in (int, str):
        return value
    if type(value) in (tuple, list):
        return tuple(_wire_snapshot(item) for item in value)
    raise TypeError('nonstandard grid wiring')


def _template_key(compiled, children, workspace_bytes, program_bytes, plan, preparation):
    from .composition import CompositionPlan, ExpressionStage
    from .grid_preparation import GridPreparationPlan
    from .ir import Kernel
    from .source_grid import CompiledGrid

    graphs = (compiled.kernel, *(child.kernel for child in children))
    if (type(compiled) is not CompiledGrid or
            any(type(graph) is not Kernel or not graph._has_standard_nodes for graph in graphs)):
        return None
    if (type(plan) is not CompositionPlan or type(plan.kernel) is not Kernel
            or not plan.kernel._has_standard_nodes
            or any(type(stage) is not ExpressionStage for stage in plan.stages)):
        return None
    geometry = (plan.kernel, _wire_snapshot((
        tuple((stage.inputs, stage.outputs) for stage in plan.stages),
        plan.output_ids, plan.intermediate_ids, plan.intermediate_layout,
        plan.scratch_layout, plan.dependencies)))
    prepared = None
    if preparation is not None:
        if type(preparation) is not GridPreparationPlan:
            return None
        prepared = _wire_snapshot((
            tuple((task.stage, task.workspace_offset) for task in preparation.tasks),
            tuple((edge.source, edge.target) for edge in preparation.dependencies.edges)))
    sizes = (compiled.grid, workspace_bytes, program_bytes,
             tuple(child.workspace_bytes for child in children))
    if (type(compiled.grid) is not tuple or
            any(type(value) is not int for value in (*compiled.grid, workspace_bytes,
                                                     program_bytes, *sizes[3]))):
        return None
    return graphs, sizes, geometry, prepared


def _cached_template(compiled, children, *, workspace_bytes, program_bytes, plan, preparation):
    # The record owns only graphs and address-free wiring, never buffers or handles.
    try:
        key = _template_key(compiled, children, workspace_bytes, program_bytes, plan, preparation)
    except TypeError:
        key = None
    previous = compiled.core.__dict__.get('_grid_template_record') if key is not None else None
    if previous is not None and previous[0] == key:
        prove_grid_shape(compiled.kernel, compiled.grid)
        for child in children:
            if child.kernel.is_concrete is not True:
                raise ValueError('native grid requires concrete child kernels')
            validate_access_metadata(child.kernel, child.metadata['metadata'])
        spec = json.loads(previous[1])
        assertions = previous[2]
        for task, messages in zip(spec['tasks'], assertions):
            child = children[task['stage']]
            task.update(assertions=dict(messages),
                output_strides=child.metadata['metadata'].get('abi', 2) == 3,
                target=child.metadata['metadata'].get('target') or {})
        return spec
    spec = grid_template_plan(compiled.kernel, compiled.grid, children,
        workspace_bytes=workspace_bytes, program_bytes=program_bytes,
        plan=plan, preparation=preparation)
    if key is not None:
        # Assertion status keys are integers; keep them outside JSON, like live metadata.
        tasks = [dict(task) for task in spec['tasks']]
        assertions = tuple(tuple(task.pop('assertions').items()) for task in tasks)
        for task in tasks:
            task.pop('target')
            task.pop('output_strides')
        encoded = json.dumps(dict(spec, tasks=tasks), separators=(',', ':'), allow_nan=False)
        object.__setattr__(compiled.core, '_grid_template_record', (key, encoded, assertions))
    return spec


def grid_template_plan(kernel, grid, children, *, workspace_bytes, program_bytes,
                       plan=None, preparation=None):
    """No tensor data or PreparedCall is needed to construct this fixed plan.

    Common affine ownership is proved across the whole grid. Only one program's
    wiring is emitted; the native entry binds checked offsets for each program.
    """
    prove_grid_shape(kernel, grid)
    count = math.prod(grid)
    ordinary = tuple(n for n in kernel.inputs if not n.attr('name').startswith('_aks_grid_id_'))
    access = {r.name: r for r in input_accesses(kernel)}
    spec = dict(grid=True, grid_shape=list(grid),
                inputs=[_contract(n) for n in ordinary],
                outputs=[_contract(n, grid) for n in kernel.outputs],
                temporaries=[], constants=[dict(dtype='i32', shape=[count, len(grid)])],
                tasks=[], parents=[], copies=[], workspace=workspace_bytes)
    for node, row in zip(ordinary, spec['inputs']):
        mode = access[node.attr('name')]
        if mode.reference: row.update(reference=True, read=mode.read, write=mode.write)
    names = {n.attr('name'): _view(i, n.shape) for i, n in enumerate(ordinary)}
    composed = plan is not None
    for child in children:
        if child.kernel.is_concrete is not True:
            raise ValueError('native grid requires concrete child kernels')
        validate_access_metadata(child.kernel, child.metadata['metadata'])
    dependencies = (preparation.dependencies if preparation is not None else
                    _dependencies(plan, children) if composed else None)
    root_ids = plan.output_ids if composed else tuple(range(len(kernel.outputs)))
    canonical = {}
    for index, root in enumerate(root_ids):
        if root in canonical: spec['copies'].append([canonical[root], index])
        else: canonical[root] = index
    stride = (program_bytes + 63) // 64 * 64
    spec['program_stride'] = stride
    temp_count = len(plan.intermediate_ids) if composed and count else 0
    coordinate_root = len(ordinary) + len(kernel.outputs) + temp_count
    if count:
        position = (0,) * len(grid)
        values = dict(names)
        for axis in range(len(grid)):
            values[f'_aks_grid_id_{axis}'] = dict(root=coordinate_root, shape=[], origin=[0, axis], strides=[])
        outputs = {root: _view(len(ordinary) + index, kernel.outputs[index].shape, position)
                   for root, index in canonical.items()}
        base = 0
        if composed:
            offsets, intermediate_bytes = plan.intermediate_layout
            temporaries = {}
            for root, offset in zip(plan.intermediate_ids, offsets):
                node = kernel.nodes[root]
                index = len(ordinary) + len(kernel.outputs) + len(spec['temporaries'])
                spec['temporaries'].append(dict(**_contract(node), offset=base + offset))
                temporaries[root] = _view(index, node.shape)
            stage_inputs, stage_outputs = _composition_bindings(plan, values, outputs, temporaries)
            scratch = tuple(base + intermediate_bytes + o for o in plan.scratch_layout[0])
            if preparation is not None:
                tasks = preparation.tasks
                stage_inputs = tuple(stage_inputs[t.stage] for t in tasks)
                stage_outputs = tuple(stage_outputs[t.stage] for t in tasks)
                scratch = tuple(base + t.workspace_offset for t in tasks)
        else:
            stage_inputs, stage_outputs, scratch = (values,), (tuple(outputs.values()),), (base,)
        first = len(spec['tasks'])
        for stage, (child, inputs, destinations, offset) in enumerate(zip(children, stage_inputs, stage_outputs, scratch)):
            spec['tasks'].append(dict(stage=stage,
                assertions=assertion_messages(child.kernel),
                inputs=[inputs[n.attr('name')] for n in child.kernel.inputs], destinations=list(destinations),
                workspace=offset, workspace_bytes=child.workspace_bytes,
                output_strides=child.metadata['metadata'].get('abi', 2) == 3,
                target=child.metadata['metadata'].get('target') or {}))
            spec['parents'].append([] if dependencies is None else
                                   [first + e.source for e in dependencies.edges if e.target == stage])
    return spec


def _preparation_contract(compiled):
    return preparation_contract(compiled.core.executable._preparation.plan)


def preparation_contract(prepared):
    """Prove fresh contiguous outputs and retain only external input guards."""
    from .grid_preparation import restore_grid_preparations
    plan = prepared.composition
    record = json.loads(prepared.bindings)
    record['outputs'] = False
    record['views'] = record['views'][:len(plan.kernel.inputs)]
    slots = {view['storage'] for view in record['views']}
    record['storage_bytes'] = record['storage_bytes'][:len(slots)]
    restored = restore_grid_preparations(plan, record,
        _programs={i: program for i, (program, _) in prepared.preflight.programs})
    if restored.preflight.layout != prepared.preflight.layout or restored.tasks != prepared.tasks:
        raise ValueError('native grid preparation requires compatible contiguous outputs')
    return [dict(strides=view['strides'], storage=view['storage'], offset=view['offset'])
            for node, view in zip(plan.kernel.inputs, record['views'])
            if not node.attr('name').startswith('_aks_grid_id_')]


def grid_spec(compiled):
    compiled._check_budget()
    prove_grid_shape(compiled.kernel, compiled.grid)
    count = math.prod(compiled.grid)
    pointer = lambda function: ctypes.cast(function, ctypes.c_void_p).value
    pool = None
    if count:
        pool = compiled._get_pool()
        from .grid_budget import pool_storage
        compiled._check_budget(storage=pool_storage(pool))
    if getattr(compiled, '_shared', None) is not None:
        from .grid_shared_tensor import shared_tensor_spec
        with pool._borrow():
            return shared_tensor_spec(compiled, pool), pool
    spec = grid_template(compiled)
    if compiled.core.schedule is None and compiled.core.executable._preparation is not None:
        spec['preparation_bindings'] = _preparation_contract(compiled)
    if count:
        with pool._borrow():
            if not hasattr(pool._handle, 'aks_graph_create'):
                raise NotImplementedError('native grids require a pool with ready graph support')
            spec.update(pool=pool._pointer.value, graph_create=pointer(pool._handle.aks_graph_create),
                        graph_run=pointer(pool._handle.aks_pool_run_graph),
                        graph_destroy=pointer(pool._handle.aks_graph_destroy))
            if all(hasattr(pool._handle, name) for name in ('aks_grid_create', 'aks_pool_run_grid_bound')):
                spec.update(grid_create=pointer(pool._handle.aks_grid_create),
                            grid_run=pointer(pool._handle.aks_pool_run_grid_bound))
                if pool_storage(pool).slot_workspace:
                    spec.update(grid_create_slots=pointer(pool._handle.aks_grid_create_slots),
                                workspace_slots=min(count, len(pool.cpus)))
    return spec, pool
