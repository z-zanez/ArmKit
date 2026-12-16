"""Full prepared-grid identities for search-local execution deduplication.

Inspection is outside timing. Unsupported launch kinds and legacy runtimes fail
closed rather than identifying only the primary numerical library. Contents,
placement and machine conditions remain the search controller's responsibility.
The version-one contract preserves existing benchmark evidence exactly.
"""
import hashlib
import json
from pathlib import Path

from aks.runtime import file_hash


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def grid_execution_identity(call):
    from aks.source_grid import PreparedGrid
    from aks.grid_launch import PreparedCompactGrid
    from aks.grid_shared_launch import PreparedSharedGrid
    from aks.grid_shared_bundle import _layout

    if type(call) is not PreparedGrid:
        raise TypeError('execution identity requires a prepared source grid')
    with call._borrow():
        compiled = call.compiled
        batch = call.native_call.batch
        composed = compiled.core.schedule is None
        if type(batch) not in (PreparedCompactGrid, PreparedSharedGrid):
            raise NotImplementedError('only serial compact/shared grid contracts are supported')
        batch._validate_metadata()
        if composed and (type(batch) is not PreparedCompactGrid or compiled._shared is not None
                         or not hasattr(batch, '_execution_identity_template')):
            raise NotImplementedError('composed identities require captured compact wiring')
        children = compiled.core.executable.execution_children if composed else ()
        binaries = (tuple({id(child): child for child in children}.values()) if composed else
                    compiled._shared.binaries if compiled._shared is not None
                    else (compiled.core.executable,))
        if tuple(batch._executables) != tuple(binaries):
            raise ValueError('loaded execution stages differ from the compiled grid')
        stages, paths = [], []
        for binary in binaries:
            actual = file_hash(binary.library)
            if actual != binary.metadata['library_sha256']:
                raise ValueError('execution library changed after loading')
            stages.append(dict(binary=actual, abi=binary.metadata['metadata']['abi']))
            paths.append(str(binary.library))
        pool = batch.pool
        contract = dict(version=1, kind=type(batch).__name__, grid=list(compiled.grid),
            workspace=compiled.workspace_bytes, workers=len(pool.cpus),
            target=pool.target.to_dict(), pool=file_hash(pool.library),
            stages=stages, shared_layout=(_layout(compiled._shared.lowering)
                                        if compiled._shared is not None else None),
            arguments=compiled.core.argument_schema,
            kernel=compiled.kernel.to_dict(include_sources=False))
        # Python constructs native graph descriptors. A runtime DLL hash alone
        # cannot identify changes to that wiring or its storage rules.
        package = Path(__import__('aks').__file__).parent
        contract['launch_sources'] = {name: file_hash(package/name) for name in (
            'grid_launch.py', 'grid_shared_launch.py', 'grid_tensor_plan.py',
            'source_grid.py', 'grid_budget.py', 'graph.py', 'pool.py')}
        graph = getattr(batch, '_graph', None)
        partition = getattr(graph, 'partition_library', None)
        if partition is not None:
            actual = file_hash(partition._name)
            if actual != graph.partition_sha256:
                raise ValueError('grid partition library changed after loading')
            contract['launch_sources']['partition'] = actual
            paths.append(partition._name)
        if compiled._shared is not None and compiled._shared.domain is not None:
            binary = compiled._shared.domain
            actual = file_hash(binary.library)
            if actual != binary.metadata['library_sha256']:
                raise ValueError('domain adapter changed after loading')
            contract['launch_sources']['domain_adapter'] = dict(binary=actual,
                source=binary.metadata['metadata']['source_sha256'],
                binding=file_hash(package/'grid_shared_domain.py'))
            paths.append(str(binary.library))
        # Include all public and scratch view geometry, but not absolute
        # addresses. Contents and placement are controlled by the paired harness.
        contract['buffers'] = [dict(shape=list(a.shape), strides=list(a.strides),
            dtype=a.dtype.str, alignment=int(a.ctypes.data % 64)) for a in call.native_call.buffers]
        if composed:
            from .group_tuning_state import binding_layout
            from .tuning_equivalence import _DESCRIPTIVE_FIELDS
            if tuple(c.executable for c in batch.calls) != tuple(children):
                raise ValueError('prepared composition task order differs from compiled stages')
            contract['version'] = 2
            contract['template'] = json.loads(batch._execution_identity_template)
            contract['task_stages'] = [next(i for i, b in enumerate(binaries) if b is child)
                                       for child in children]
            # Preserve alias/storage offsets across public views and every
            # first-program task, including intermediate and scratch slices.
            arrays = list(call.native_call.buffers)
            task_views = []
            for task in batch.calls:
                start = len(arrays)
                arrays.extend((*task.inputs, *task.outputs, task.workspace))
                task_views.append(dict(start=start, inputs=len(task.inputs), outputs=len(task.outputs)))
            contract['bindings'] = binding_layout(tuple(arrays))
            contract['task_views'] = task_views
            for stage, binary in zip(stages, binaries):
                stage['metadata'] = {k: v for k, v in binary.metadata['metadata'].items()
                                     if k not in _DESCRIPTIVE_FIELDS}
            contract['launch_sources'].update({name: file_hash(package/name) for name in (
                'grid_composition.py', 'composition.py', 'grid_preparation.py',
                'composition_preparation.py', 'group_tuning_state.py')})
        contract = json.loads(json.dumps(contract, allow_nan=False))
        return dict(digest=_digest(contract), contract=contract, libraries=paths,
                    cpus=list(pool.cpus))
