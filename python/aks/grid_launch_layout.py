"""Immutable pointer geometry for ordinary composed-grid launches."""
from dataclasses import dataclass
import json
import math

from .access import input_accesses, validate_access_metadata
from .grid_memory import prove_grid_shape
from .grid_tensor_plan import _cached_template, _template_key


@dataclass(frozen=True)
class _LaunchLayout:
    key: tuple
    pointers: tuple
    program_stride: int
    encoded: str
    assertions: tuple
    dependencies: object


def launch_layout(compiled):
    core = compiled.core
    if core.schedule is not None or getattr(compiled, '_shared', None) is not None:
        return None
    executable = core.executable
    children, plan = executable.execution_children, executable.plan
    prepared = executable._preparation
    preparation = None if prepared is None else prepared.plan
    arguments = dict(workspace_bytes=compiled.workspace_bytes,
                     program_bytes=core.workspace_bytes, plan=plan, preparation=preparation)
    try:
        key = _template_key(compiled, children, **arguments)
    except TypeError:
        return None
    if key is None:
        return None
    previous = core.__dict__.get('_grid_launch_layout')
    if previous is not None and previous.key == key:
        prove_grid_shape(compiled.kernel, compiled.grid)
        for child in children:
            if child.kernel.is_concrete is not True:
                raise ValueError('native grid requires concrete child kernels')
            validate_access_metadata(child.kernel, child.metadata['metadata'])
        return previous

    spec = _cached_template(compiled, children, **arguments)
    ordinary = len(spec['inputs'])
    output_end = ordinary + len(spec['outputs'])
    coordinate = output_end + len(spec['temporaries'])

    def pointer(view):
        root = view['root']
        if root == coordinate:
            return 0, view['origin'][1]
        if root < ordinary:
            return 0, -1
        if root < output_end:
            node = compiled.kernel.outputs[root - ordinary]
            return math.prod(node.shape) * node.dtype.itemsize, -1
        # The caller resolves the temporary's slot-relative addressing mode.
        return spec['program_stride'], -2

    pointers = tuple((tuple(map(pointer, task['inputs'])),
                      tuple(map(pointer, task['destinations']))) for task in spec['tasks'])
    tasks = [dict(task) for task in spec['tasks']]
    assertions = tuple(tuple(task.pop('assertions').items()) for task in tasks)
    for task in tasks:
        task.pop('target')
        task.pop('output_strides')
    encoded = json.dumps(dict(spec, tasks=tasks), separators=(',', ':'), allow_nan=False)
    dependencies = None
    if prepared is None and not any(record.write for graph in (plan.kernel, *(c.kernel for c in children))
                                    for record in input_accesses(graph)):
        from .grid_tensor_plan import _dependencies
        dependencies = _dependencies(plan, children)
    record = _LaunchLayout(key, pointers, spec['program_stride'], encoded, assertions, dependencies)
    object.__setattr__(core, '_grid_launch_layout', record)
    return record


def launch_identity(compiled, layout, dependencies, slots):
    """Snapshot live metadata and hazards; never cache buffers or native handles."""
    children = compiled.core.executable.execution_children
    parents = tuple(tuple(e.source for e in dependencies.edges if e.target == i)
                    for i in range(len(layout.pointers)))
    metadata = tuple((child.metadata['metadata'].get('abi', 2) == 3,
                      json.dumps(child.metadata['metadata'].get('target') or {},
                                 sort_keys=True, allow_nan=False)) for child in children)
    previous = compiled.core.__dict__.get('_grid_launch_identity')
    signature = parents, slots, metadata
    if previous is not None and previous[0] is layout and previous[1] == signature:
        return previous[2]
    spec = json.loads(layout.encoded)
    for i, (task, messages, (strided, target)) in enumerate(zip(spec['tasks'], layout.assertions, metadata)):
        task.update(stage=i, assertions=dict(messages), output_strides=strided, target=json.loads(target))
    spec.update(parents=parents, workspace_slots=slots)
    encoded = json.dumps(spec, sort_keys=True, allow_nan=False)
    object.__setattr__(compiled.core, '_grid_launch_identity', (layout, signature, encoded))
    return encoded
