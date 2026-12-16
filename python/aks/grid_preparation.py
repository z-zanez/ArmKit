"""Pool-independent preparation tasks for one logical grid program.

Sharing is local to one program. The caller must preserve the returned task
order and dependencies when expanding this plan across a launch grid.
"""

from dataclasses import dataclass
import json

import numpy as np

from .composition import _prepare_composition_buffers
from .composition_preparation import (_inspect_composition_preparations,
    _inspect_composition_bindings, _inspect_composition_storage,
    _lower_composition_programs, _preparation_sources)


@dataclass(frozen=True)
class GridPreparationTask:
    node: tuple
    stage: int
    workspace_offset: int
    workspace_bytes: int


@dataclass(frozen=True)
class GridPreparationPlan:
    composition: object
    preflight: object
    tasks: tuple
    bindings: str

    @property
    def workspace_bytes(self): return self.preflight.workspace_bytes

    @property
    def dependencies(self): return self.preflight.layout.dependencies

    def validate_bindings(self, inputs, outputs=None):
        programs = {i: program for i, (program, _) in self.preflight.programs}
        _inspect_composition_bindings(self.composition, inputs, outputs, programs, hoist_single=True)
        record = _binding_record(self.composition, inputs, outputs,
            bounded_lookahead=json.loads(self.bindings)['bounded_lookahead'])
        try:
            current = restore_grid_preparations(self.composition, record, _programs=programs)
        except NotImplementedError as error:
            raise ValueError('grid preparation bindings changed the shared preparation layout') from error
        if current.preflight.layout != self.preflight.layout:
            raise ValueError('grid preparation bindings changed the shared preparation layout')
        return current.preflight


def _binding_record(plan, inputs, outputs, *, bounded_lookahead=False):
    from .group_tuning_state import binding_layout
    arrays = tuple(inputs[n.attr('name')] for n in plan.kernel.inputs)
    return dict(binding_layout((*arrays, *(outputs or ()))), outputs=outputs is not None,
                bounded_lookahead=bounded_lookahead)


def restore_grid_preparations(plan, record, *, compiler=None, _programs=None):
    """Reconstruct using metadata only; never fabricate executable pointers."""
    from .tensor_metadata import _TensorView
    if (type(record) is not dict or set(record) != {'views', 'storage_bytes', 'outputs', 'bounded_lookahead'}
            or type(record['views']) is not list or type(record['storage_bytes']) is not list
            or type(record['outputs']) is not bool or type(record['bounded_lookahead']) is not bool):
        raise ValueError('invalid grid preparation bindings')
    nodes = (*plan.kernel.inputs, *(plan.kernel.outputs if record['outputs'] else ()))
    if len(record['views']) != len(nodes): raise ValueError('grid preparation binding count differs')
    sizes = record['storage_bytes']
    if any(type(n) is not int or not 0 <= n < 2**63 for n in sizes):
        raise ValueError('invalid grid preparation storage size')
    arrays, seen = [], set()
    for node, view in zip(nodes, record['views']):
        if (type(view) is not dict or set(view) != {'dtype', 'shape', 'strides', 'writeable', 'storage', 'offset'}
                or view['dtype'] != np.dtype(node.dtype.numpy_name).name
                or type(view['shape']) is not list or view['shape'] != list(node.shape)
                or type(view['strides']) is not list or type(view['writeable']) is not bool
                or type(view['storage']) is not int or not 0 <= view['storage'] < len(sizes)):
            raise ValueError('invalid grid preparation view')
        slot = view['storage']
        if slot not in seen and slot != len(seen): raise ValueError('noncanonical grid preparation storage')
        seen.add(slot)
        array = _TensorView('external-'+str(slot), tuple(view['shape']), tuple(view['strides']),
                            np.dtype(node.dtype.numpy_name).itemsize, view['offset'])
        low, high = array.bounds()
        if not 0 <= low <= high <= sizes[slot]: raise ValueError('grid preparation view exceeds storage')
        arrays.append(array)
    if len(seen) != len(sizes): raise ValueError('unused grid preparation storage')
    count = len(plan.kernel.inputs)
    inputs = dict(zip((n.attr('name') for n in plan.kernel.inputs), arrays[:count]))
    roots = {}
    if record['outputs']:
        from .composition_preparation import _metadata_overlap
        for index, array, view in zip(plan.output_ids, arrays[count:], record['views'][count:]):
            if not view['writeable']: raise ValueError('grid preparation output is read-only')
            if index in roots and roots[index] != array: raise ValueError('repeated grid output differs')
            if any(_metadata_overlap(array, other) for other in inputs.values()) or any(
                    _metadata_overlap(array, other) for key, other in roots.items() if key != index):
                raise ValueError('grid preparation outputs overlap')
            roots[index] = array
    else:
        roots = {i: _TensorView.contiguous('output-'+str(i), plan.kernel.nodes[i].shape,
            np.dtype(plan.kernel.nodes[i].dtype.numpy_name).itemsize) for i in plan.output_ids}
    programs = _lower_composition_programs(plan, compiler=compiler) if _programs is None else _programs
    preflight = _inspect_composition_storage(plan, inputs, roots, programs, hoist_single=True,
        bounded_lookahead=record['bounded_lookahead'])
    return _grid_preparation_plan(plan, preflight, json.dumps(record, sort_keys=True))


def inspect_grid_preparations(plan, inputs, *, outputs=None, compiler=None, bounded_lookahead=False):
    if any(stage.schedule.threads != 1 for stage in plan.stages):
        raise ValueError('grid preparations require serial per-program stages')
    preflight = _inspect_composition_preparations(plan, inputs, outputs=outputs,
        hoist_single=True, compiler=compiler, bounded_lookahead=bounded_lookahead)
    return restore_grid_preparations(plan, _binding_record(plan, inputs, outputs, bounded_lookahead=bounded_lookahead),
        _programs={i: program for i, (program, _) in preflight.programs})


def _grid_preparation_plan(plan, preflight, bindings):
    if not preflight.layout.groups:
        raise NotImplementedError('grid program has no shared or early operand preparations')
    layout = preflight.layout
    tasks = []
    for node in layout.nodes:
        role, index = node
        stage = layout.groups[index].source[0] if role == 'prepare' else index
        selected = role == 'prepare' or layout.private_offsets[stage] is not None
        offset = (preflight.packing_offset if selected else
                  plan.intermediate_layout[1] + plan.scratch_layout[0][stage])
        size = layout.workspace_bytes if selected else plan.estimate.members[stage].workspace_bytes
        if offset + size > preflight.workspace_bytes:
            raise ValueError('grid preparation task exceeds per-program workspace')
        tasks.append(GridPreparationTask(node, stage, offset, size))
    return GridPreparationPlan(plan, preflight, tuple(tasks), bindings)


@dataclass(frozen=True)
class CompiledGridPreparation:
    plan: GridPreparationPlan
    stages: tuple

    def bind(self, children, inputs, outputs, workspace):
        """Bind without creating a pool, dispatching work or compiling a fallback."""
        from .runtime import PreparedCall
        plan = self.plan.composition
        self.plan.validate_bindings(inputs, outputs)
        if len(children) != len(plan.stages):
            raise ValueError('grid preparation child count differs from composition')
        arrays, destinations, scratch, _, storage = _prepare_composition_buffers(
            plan, inputs, outputs, workspace, required_bytes=self.plan.workspace_bytes)
        # Ordinary binding validates every child ABI before replacing its work
        # with compiler-owned preparation and relocated consumer tasks.
        original = tuple(child.prepare(**values, outputs=out,
            workspace=scratch[offset:offset + child.workspace_bytes])
            for child, values, out, offset in zip(children, arrays, destinations, plan.scratch_layout[0]))
        selected = dict(self.stages)
        calls = []
        for task in self.plan.tasks:
            call = original[task.stage]
            if task.node in selected:
                binary = selected[task.node]
                binary._check_target(plan.target)
                call = PreparedCall(binary, call.inputs, call.outputs,
                    storage.reshape(-1)[task.workspace_offset:task.workspace_offset + task.workspace_bytes])
            calls.append(call)
        return tuple(calls)


def build_grid_preparations(plan, compiler):
    from .shared_launch import _StageBinary
    stages = []
    for node, spec, source, metadata in _preparation_sources(plan.preflight, plan.composition, compiler):
        library, saved = compiler._build_artifact(source, metadata['backend'], metadata)
        binary = _StageBinary(spec, library, saved)
        binary._check_target(plan.composition.target)
        stages.append((node, binary))
    expected = {task.node: task for task in plan.tasks
                if task.node[0] == 'prepare' or plan.preflight.layout.private_offsets[task.stage] is not None}
    if len(stages) != len(expected) or {node for node, _ in stages} != set(expected):
        raise ValueError('grid preparation compilation differs from task plan')
    for node, binary in stages:
        task = expected[node]
        if (binary.kernel.digest != plan.composition.stages[task.stage].kernel.digest
                or binary.workspace_bytes != task.workspace_bytes):
            raise ValueError('grid preparation compilation differs from task ABI')
    return CompiledGridPreparation(plan, tuple(stages))
