"""Whole-DAG packing bundles; internal stages are never standalone operators."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .bundle import _elf, _requirements
from .graph_preparation import (_PreparationBinding, _bind_preparation_graph,
    _graph_stage_sources, _inspect_preparation_bindings)
from .runtime import Compiler, PreparedCall, file_hash
from .target import Target


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _preparation_storage(data, layout):
    """Place shared scratch only in private storage of replaced calls."""
    from .program_bundle import _view_extent
    sizes = tuple(s['bytes'] for s in data['storages'])
    protected, candidates = set(), set()
    for index, call_index in enumerate(data['sequence']):
        call = data['calls'][call_index]
        protected.update((*call['inputs'], *call['outputs']))
        if layout.private_offsets[index] is None:
            protected.add(call['workspace'])
        else:
            candidates.add(data['views'][call['workspace']]['storage'])
    high = [0] * len(sizes)
    for index in protected:
        view = data['views'][index]
        low, end = _view_extent(view)
        if end > low:
            high[view['storage']] = max(high[view['storage']], end)
    size = layout.workspace_bytes
    # A separate allocation remains the fallback and bounds any capacity growth.
    best = (size, len(sizes), 0, size)
    for slot in sorted(candidates):
        if data['storages'][slot]['anchor'] is not None:
            continue
        offset = (high[slot]+63)//64*64
        capacity = max(sizes[slot], offset+size)
        best = min(best, (capacity-sizes[slot], slot, offset, capacity))
    _, slot, offset, capacity = best
    capacities = list(sizes)
    if slot == len(sizes): capacities.append(capacity)
    else: capacities[slot] = capacity
    return slot, offset, tuple(capacities)


def export_preparation_program(program, destination, *, bindings):
    from .program_bundle import ProgramBundle, export_program
    from .shared_launch import _StageBinary
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    original = program._original_preparation_graph
    if hasattr(original, '_original_preparation_graph'):
        raise ValueError('nested graph preparation exports are unsupported')
    with tempfile.TemporaryDirectory(prefix='.aks-prepared-program-', dir=destination.parent) as temporary:
        root = Path(temporary)/'program'
        export_program(original, root, bindings=bindings)
        with program.pool._borrow(), program._claim_all():
            program._validate_metadata()
            original._validate_metadata()
            data = json.loads((root/'program.json').read_text(encoding='utf-8'))
            layout = program.preparation_plan
            if len(layout['nodes']) != len(program.original_calls):
                raise ValueError('preparation graph node count differs')
            if _canonical(program.dependency_plan.to_dict()) != _canonical(layout['dependencies']):
                raise ValueError('preparation graph dependencies differ')
            entries = []
            for node, call in zip(layout['nodes'], program.original_calls):
                if type(call.executable) is not _StageBinary:
                    if node[0] != 'call' or call is not original.original_calls[node[1]]:
                        raise ValueError('ordinary preparation graph call differs')
                    continue
                exe = call.executable
                artifact = json.loads(_canonical(exe.metadata))
                source_call = original.original_calls[artifact['metadata']['preparation_stage']['task']]
                if (len(call.inputs) != len(source_call.inputs) or len(call.outputs) != len(source_call.outputs)
                        or any(a is not b for a, b in zip(call.inputs+call.outputs, source_call.inputs+source_call.outputs))
                        or call.workspace.ctypes.data != program.preparation_workspace.ctypes.data
                        or call.workspace.nbytes != program.preparation_workspace.nbytes):
                    raise ValueError('preparation stage bindings differ')
                if artifact['metadata']['kernel'] != exe.kernel.to_dict(include_sources=False):
                    raise ValueError('preparation kernel metadata differs')
                name = f'preparations/{len(entries)}/kernel.so'
                path = root/name
                path.parent.mkdir(parents=True)
                if exe.library.is_symlink():
                    raise ValueError('linked source artifacts are unsupported')
                shutil.copyfile(exe.library, path)
                digest = file_hash(path)
                if digest != artifact['library_sha256'] or file_hash(exe.library) != digest:
                    raise ValueError('preparation library changed during export')
                data['files'][name] = digest
                entries.append(dict(node=node, library=name, artifact=artifact))
            if not entries:
                raise ValueError('preparation export requires at least one shared producer')
            entries.sort(key=lambda entry: (
                entry['artifact']['metadata']['preparation_stage']['task'],
                entry['artifact']['metadata']['preparation_stage']['role'] == 'compute',
                entry['artifact']['metadata']['preparation_stage']['region'] or 0))
            data.update(version=2, shared_preparation=dict(target=program.pool.target.to_dict(),
                        layout=layout, stages=entries))
            (root/'program.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
            ProgramBundle(root)
            program._validate_metadata()
            if destination.exists():
                raise FileExistsError(destination)
            os.rename(root, destination)
    return destination


def validate_preparation_program(bundle):
    """Re-prove versions, compact scratch and exact sources without loading code."""
    from .program_bundle import _layout_plan, _virtual_views
    data = bundle._manifest
    saved = data['shared_preparation']
    if (type(saved) is not dict or set(saved) != {'target', 'layout', 'stages'}
            or type(saved['target']) is not dict or type(saved['layout']) is not dict
            or type(saved['stages']) is not list or not saved['stages']):
        raise ValueError('invalid program preparation structure')
    target = Target(**saved['target'])
    plan = _layout_plan(data)
    if plan.to_dict() != data['dependency_plan']:
        raise ValueError('serialized program memory dependencies differ')
    arrays, overlap = _virtual_views(data)
    records = {id(array): view for array, view in zip(arrays, data['views'])}

    def signature(array, node):
        view = records[id(array)]
        return (view['storage'], view['offset'], array.dtype.str, array.shape, array.strides)

    def storage(array, node):
        view = records[id(array)]
        return view['storage'], view['offset']

    bindings = []
    for index in data['sequence']:
        call = data['calls'][index]
        operator = bundle._operators[call['operator']]
        manifest = operator.manifest
        metadata = (manifest['libraries'][manifest['children'][0]]['artifact']['metadata']
                    if manifest['kind'] == 'serial' else {})
        inputs = tuple(arrays[i] for i in call['inputs'])
        writes = tuple(arrays[i] for i in call['outputs'])
        writes += tuple(a for a, access in zip(inputs, call.get('input_access', ())) if access['write'])
        bindings.append(_PreparationBinding(operator.kernel, metadata, inputs, writes,
                                            arrays[call['workspace']].nbytes))
    first = saved['stages'][0]
    if type(first) is not dict or type(first.get('artifact')) is not dict:
        raise ValueError('invalid preparation artifact')
    first_metadata = first['artifact'].get('metadata')
    if type(first_metadata) is not dict or type(first_metadata.get('toolchain')) is not dict:
        raise ValueError('invalid preparation toolchain identity')
    compiler = Compiler.__new__(Compiler)
    compiler.identity = first_metadata['toolchain']
    version = saved['layout'].get('version')
    inline = version == 9
    if inline:
        version = saved['layout'].get('base_version')
        if type(version) is not int or version not in range(1, 9):
            raise ValueError('invalid inlined preparation base version')

    def inspect_bindings(*args, **kwargs):
        layout, programs = _inspect_preparation_bindings(*args, **kwargs)
        if inline:
            from .preparation_inlining import inline_ordered_preparations
            layout = inline_ordered_preparations(layout)
        return layout, programs

    compact_storage = version == 8
    hoist_single = version in (6, 7) or (version == 8 and bool(saved['layout'].get('early_preparation_executions')))
    bounded_lookahead = version == 7 or (version == 8 and saved['layout'].get('preparation_window') == 'one-predecessor')
    reuse_storage = version == 5 or (
        (hoist_single or compact_storage) and saved['layout'].get('storage_reuse') == 'dependency-lifetimes')
    layout, programs = inspect_bindings(bindings, plan, compiler, target,
        overlap=overlap, signature=signature, storage=storage,
        reuse_storage=reuse_storage, hoist_single=hoist_single,
        bounded_lookahead=bounded_lookahead, compact_storage=compact_storage)
    if _canonical(layout.to_dict()) != _canonical(saved['layout']):
        # Pre-expression bundles canonicalize input views but keep computed DAGs.
        layout, programs = inspect_bindings(bindings, plan, compiler, target,
            overlap=overlap, signature=signature, storage=storage, canonical_expressions=False,
            reuse_storage=reuse_storage, hoist_single=hoist_single, bounded_lookahead=bounded_lookahead,
            compact_storage=compact_storage)
    if _canonical(layout.to_dict()) != _canonical(saved['layout']):
        # Older packages identify input expressions rather than physical views.
        layout, programs = inspect_bindings(bindings, plan, compiler, target,
            overlap=overlap, signature=signature, canonical_views=False,
            reuse_storage=reuse_storage, hoist_single=hoist_single, bounded_lookahead=bounded_lookahead,
            compact_storage=compact_storage)
    if _canonical(layout.to_dict()) != _canonical(saved['layout']):
        # Pre-demand bundles retain packing used only by an unselected branch.
        layout, programs = inspect_bindings(bindings, plan, compiler, target,
            overlap=overlap, signature=signature, canonical_views=False,
            prune_unused=False, reuse_storage=reuse_storage,
            hoist_single=hoist_single, bounded_lookahead=bounded_lookahead, compact_storage=compact_storage)
    if _canonical(layout.to_dict()) != _canonical(saved['layout']):
        # Activity-filtered bundles before direct-buffer specialization retain
        # guarded private allocations. Reconstruct their exact source contract.
        layout, programs = inspect_bindings(bindings, plan, compiler, target,
            overlap=overlap, signature=signature, canonical_views=False,
            eliminate_inactive=False, prune_unused=False,
            reuse_storage=reuse_storage, hoist_single=hoist_single, bounded_lookahead=bounded_lookahead,
            compact_storage=compact_storage)
    if _canonical(layout.to_dict()) != _canonical(saved['layout']):
        # Older bundles can contain guarded producers that perform no packing.
        # Re-prove that exact historical plan and all its sources, not just its ABI.
        layout, programs = inspect_bindings(bindings, plan, compiler, target,
            overlap=overlap, signature=signature, canonical_views=False,
            prune_inactive=False, prune_unused=False,
            reuse_storage=reuse_storage, hoist_single=hoist_single, bounded_lookahead=bounded_lookahead,
            compact_storage=compact_storage)
    if _canonical(layout.to_dict()) != _canonical(saved['layout']):
        raise ValueError('shared preparation layout differs from reconstructed program')
    expected = tuple(_graph_stage_sources(layout, programs, target, compiler))
    if len(expected) != len(saved['stages']):
        raise ValueError('preparation stage count mismatch')
    libraries = set()
    for (node, spec, source, metadata), entry in zip(expected, saved['stages']):
        if (type(entry) is not dict or set(entry) != {'node', 'library', 'artifact'}
                or entry['node'] != list(node) or type(entry['artifact']) is not dict
                or entry['artifact'].get('metadata') != metadata):
            raise ValueError('preparation stage differs from reconstructed program')
        _requirements(metadata, staged=True)
        if hashlib.sha256(source.encode()).hexdigest() != metadata['source_sha256']:
            raise ValueError('preparation source identity mismatch')
        name = entry['library']
        if type(name) is not str or name in libraries or name not in data['files']:
            raise ValueError('invalid preparation library path')
        libraries.add(name)
        if data['files'][name] != entry['artifact'].get('library_sha256'):
            raise ValueError('preparation binary identity mismatch')
        if _elf(bundle._path(name)) != data['platform']:
            raise ValueError('preparation platform mismatch')
    bundle._preparation_layout = layout
    bundle._preparation_specs = tuple(row[1] for row in expected)
    bundle._preparation_storage = _preparation_storage(data, layout)


def bind_preparation_program(bundle, original, workspace, *, buffer_checks, dispatch):
    from .shared_launch import _StageBinary
    layout = bundle._preparation_layout
    calls = original.original_calls
    stages = {('call', i): call for i, call in enumerate(calls)}
    with original.pool._borrow(), original._claim_all():
        original._validate_metadata()
        for entry, spec in zip(bundle._manifest['shared_preparation']['stages'], bundle._preparation_specs):
            binary = _StageBinary(spec, bundle._path(entry['library']), entry['artifact'])
            binary._check_target(original.pool.target)
            call = calls[spec.task]
            stages[tuple(entry['node'])] = PreparedCall(binary, call.inputs, call.outputs, workspace)
    return _bind_preparation_graph(original, layout, stages, workspace,
                                   buffer_checks=buffer_checks, dispatch=dispatch)


def _prune_native_storage(data):
    """Remove dead private storage without rebasing any live or public view."""
    from .program_bundle import _view_extent
    live = set(data['bindings'].values())
    for call in data['calls']:
        live.update((*call['inputs'], *call['outputs'], call['workspace']))
    indices = sorted(live)
    views = {old: new for new, old in enumerate(indices)}
    slots = sorted({data['views'][i]['storage'] for i in indices})
    storage = {old: new for new, old in enumerate(slots)}
    capacities = {slot: 0 for slot in slots}
    for index in indices:
        view = data['views'][index]
        _, high = _view_extent(view)
        capacities[view['storage']] = max(capacities[view['storage']], high)
    data.update(
        views=[dict(data['views'][i], storage=storage[data['views'][i]['storage']]) for i in indices],
        storages=[dict(data['storages'][slot], bytes=(capacities[slot]
            if data['storages'][slot]['anchor'] is None else data['storages'][slot]['bytes'])) for slot in slots],
        bindings={name: views[index] for name, index in data['bindings'].items()},
        calls=[dict(call, inputs=[views[i] for i in call['inputs']], outputs=[views[i] for i in call['outputs']],
                    workspace=views[call['workspace']]) for call in data['calls']])


def native_preparation_plan(bundle, data, operators):
    """Embed proved stages in a whole-program C descriptor, never standalone."""
    from copy import deepcopy
    from pathlib import PurePosixPath
    layout = bundle._preparation_layout
    data, operators = deepcopy(data), deepcopy(operators)
    storage, offset, capacities = bundle._preparation_storage
    for index, size in enumerate(capacities):
        if index == len(data['storages']):
            data['storages'].append(dict(bytes=size, anchor=None))
        else:
            data['storages'][index]['bytes'] = size
    scratch = len(data['views'])
    data['views'].append(dict(dtype='uint8', shape=[layout.workspace_bytes], strides=[1],
                              offset=offset, storage=storage, writeable=True))
    nodes = {('call', i): index for i, index in enumerate(data['sequence'])}
    for entry, spec in zip(data['shared_preparation']['stages'], bundle._preparation_specs):
        original = data['calls'][data['sequence'][spec.task]]
        parent = operators[original['operator']]
        if parent['workers'] or len(parent['tasks']) != 1 or len(parent['libraries']) != 1:
            raise ValueError('DAG preparation requires a serial parent operator')
        stage = deepcopy(parent)
        metadata = entry['artifact']['metadata']
        path = PurePosixPath(entry['library'])
        stage.update(workspace=layout.workspace_bytes,
            files=[dict(path=path.name, sha256=entry['artifact']['library_sha256'])],
            libraries=[dict(file=0, workspace=layout.workspace_bytes)],
            stages=[dict(count=1, policy=2)])
        stage['tasks'][0].update(library=0, workspace=0, abi=metadata['abi'])
        operator = len(operators)
        operators.append(stage)
        data['operators'].append(path.parent.as_posix())
        nodes[tuple(entry['node'])] = len(data['calls'])
        data['calls'].append(dict(original, operator=operator, workspace=scratch))
    data.update(sequence=[nodes[node] for node in layout.nodes], policy='ready',
                dependency_plan=layout.dependencies.to_dict())
    # The C consumer executes only this sequence; superseded ordinary calls
    # need neither loading nor binding. Keep all files in the integrity manifest.
    active_calls = tuple(dict.fromkeys(data['sequence']))
    call_ids = {old: new for new, old in enumerate(active_calls)}
    active_operators = tuple(dict.fromkeys(data['calls'][i]['operator'] for i in active_calls))
    operator_ids = {old: new for new, old in enumerate(active_operators)}
    data.update(sequence=[call_ids[i] for i in data['sequence']],
        calls=[dict(data['calls'][i], operator=operator_ids[data['calls'][i]['operator']]) for i in active_calls],
        operators=[data['operators'][i] for i in active_operators])
    operators = [operators[i] for i in active_operators]
    _prune_native_storage(data)
    return data, operators
