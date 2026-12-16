"""Non-executable group reports and explicit context-checked restoration."""

import hashlib
import json
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np

from .graph import _overlap, _plan_accesses
from .access import bound_accesses, input_accesses
from .group import GroupCompilationEstimate, KernelGroup
from .group_schedule import GroupScheduleConfig
from .group_tuning import GroupTuningResult, _binaries, _group_request
from .output_layout import validate_output_view
from .program_bundle import _view_extent
from .runtime import CompilationEstimate
from .schedule import Schedule
from .target import Target
from .tuning import _json, _parallel_entry, _timing, _validate_numerics
from .tuning_rounds import report_order
from .tuning_selection import ConfirmationPolicy, confirmation_order, confirmation_summary


_OPTIONS = ('rounds', 'repetitions', 'warmups', 'max_candidates', 'workspace_limit', 'max_seconds')


def _integer(value, minimum=0):
    if type(value) is not int or value < minimum: raise ValueError('invalid group report integer')
    return value


def _number(value, minimum=0, *, positive=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < minimum or (positive and value == 0)):
        raise ValueError('invalid group report number')
    return value


def _digest(value):
    if type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('invalid group report digest')
    return value


def _binding_contract(group, context):
    """Inspect validated virtual views with the runtime's bounded overlap solver.

    Virtual arrays are metadata only. They MUST NEVER be read or executed.
    Different storage slots are disjoint, independent of their fake addresses.
    """
    layout = context['bindings']
    if set(layout) != {'views', 'storage_bytes'}: raise ValueError('invalid binding layout fields')
    views, sizes = layout['views'], layout['storage_bytes']
    if type(views) is not list or type(sizes) is not list: raise ValueError('invalid binding layout')
    if any(type(s) is not int or not 0 <= s < (1 << 61) for s in sizes):
        raise ValueError('invalid storage size')
    inputs = [n for kernel in group.kernels for n in kernel.inputs]
    outputs = [n for kernel in group.kernels for n in kernel.outputs]
    if len(views) != len(inputs)+len(outputs): raise ValueError('binding count mismatch')
    origins = {}
    for node, view in zip((*inputs, *outputs), views):
        alignment = np.dtype(node.dtype.numpy_name).alignment
        slot, offset = _integer(view['storage']), _integer(view['offset'])
        if slot not in origins or alignment > origins[slot][0]:
            origins[slot] = (alignment, (-offset) % alignment)
    arrays, used = [], []
    for index, (node, view) in enumerate(zip((*inputs, *outputs), views)):
        if set(view) != {'dtype', 'shape', 'strides', 'writeable', 'storage', 'offset'}:
            raise ValueError('invalid binding view fields')
        slot, offset = _integer(view['storage']), _integer(view['offset'])
        if slot >= len(sizes) or offset >= (1 << 61): raise ValueError('invalid binding storage')
        if slot not in used: used.append(slot)
        dtype = np.dtype(node.dtype.numpy_name)
        if (view['dtype'] != dtype.name or _json(view['shape']) != _json(list(node.shape))
                or type(view['strides']) is not list or len(view['strides']) != len(node.shape)
                or any(type(s) is not int or abs(s) >= (1 << 61) or s % dtype.itemsize for s in view['strides'])
                or type(view['writeable']) is not bool):
            raise ValueError('binding shape/dtype/stride mismatch')
        low, high = _view_extent(view)
        if low < 0 or high > sizes[slot]: raise ValueError('binding outside storage')
        proxy = SimpleNamespace(__array_interface__=dict(version=3, shape=tuple(node.shape),
            strides=tuple(view['strides']), typestr=dtype.str,
            data=((1 << 20)+origins[slot][1]+offset, not view['writeable'])))
        array = np.asarray(proxy)
        if not array.flags.aligned or array.ctypes.data % dtype.alignment:
            raise ValueError('inconsistent binding alignment')
        if index >= len(inputs): validate_output_view(array)
        arrays.append(array)
    if used != list(range(len(sizes))): raise ValueError('noncanonical binding storage order')
    slots = {id(a): v['storage'] for a, v in zip(arrays, views)}
    overlap = lambda a, b: slots[id(a)] == slots[id(b)] and _overlap(a, b)
    scratch = np.empty(0, 'u1')
    slots[id(scratch)] = -1
    plan = context['dependency_plan']
    dependencies = [(e['source'], e['target']) for e in plan['edges'] if 'explicit' in e['reasons']]
    guards, left, right = [], 0, len(inputs)
    modified_indices, modified_names = [], []
    signatures = {}
    for i, kernel in enumerate(group.kernels):
        ni, no = len(kernel.inputs), len(kernel.outputs)
        guards.append(SimpleNamespace(inputs=tuple(arrays[left:left+ni]), outputs=tuple(arrays[right:right+no]),
                                      workspace=scratch))
        guard = guards[-1]
        guard.reads, guard.writes = bound_accesses(kernel, guard.inputs, guard.outputs)
        records = input_accesses(kernel)
        modified_names.append([r.name for r in records if r.write])
        modified_indices.extend(left+j for j, r in enumerate(records) if r.write)
        for j, record in enumerate(records):
            value = guard.inputs[j]
            if record.reference:
                if not value.flags.c_contiguous or (record.write and not value.flags.writeable):
                    raise ValueError('invalid reference binding permissions or layout')
                if any(overlap(value, other) for m, other in enumerate(guard.inputs) if m != j):
                    raise ValueError('reference input aliases another input')
                if any(overlap(value, other) for other in guard.outputs):
                    raise ValueError('reference input aliases an output')
        for n, v in zip(kernel.inputs, views[left:left+ni]):
            signatures[f'{i}:{n.attr("name")}'] = dict(shape=v['shape'], strides=v['strides'], dtype=np.dtype(n.dtype.numpy_name).str)
        left, right = left+ni, right+no
    expected = _plan_accesses(guards, dependencies=dependencies, overlap=overlap).to_dict()
    if _json(plan) != _json(expected): raise ValueError('group dependency plan disagrees with bindings')
    output_signatures = [dict(shape=v['shape'], strides=v['strides'], dtype=np.dtype(n.dtype.numpy_name).str)
                         for n, v in zip(outputs, views[len(inputs):])]
    if _json(context['inputs']) != _json(signatures) or _json(context['outputs']) != _json(output_signatures):
        raise ValueError('binding signatures disagree with group context')
    flat_in, flat_out = arrays[:len(inputs)], arrays[len(inputs):]
    writable = [*range(len(inputs), len(arrays)), *modified_indices]
    left = 0
    for kernel, keys in zip(group.kernels, context['key_inputs']):
        for j, node in enumerate(kernel.inputs):
            if node.attr('name') in keys and any(overlap(arrays[left+j], arrays[w]) for w in writable):
                raise ValueError('key inputs overlap writable bindings')
        left += len(kernel.inputs)
    poison = [i for i, out in enumerate(flat_out) if not any(overlap(out, a) for a in flat_in)]
    # Object aliases need not survive rebinding, but copied snapshot bytes must
    # fall between unique-view and per-occurrence totals.
    unique = {_json(views[i]): arrays[i].nbytes for i in writable}
    return (len(poison) != len(flat_out), poison, sum(unique.values()),
            sum(arrays[i].nbytes for i in writable), modified_names)


def validate_group_report(report, *, context=None):
    """Recompute selection/resources/layouts; do not compile or load binaries."""
    try:
        return _validate_group_report(report, context=context)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError('malformed group tuning report') from error


def _validate_group_report(report, *, context=None):
    if report['format'] != 'aks-group-tuning' or type(report['version']) is not int or report['version'] != 1:
        raise ValueError('unsupported group report format/version')
    _json(report)
    if report['release_accepted'] is not False or report['automatic_policy_changed'] is not False:
        raise ValueError('group report cannot claim release acceptance or automatic policy changes')
    if report['timing'] not in (_timing('checked'), _timing('native')):
        raise ValueError('invalid group timing boundary')
    _parallel_entry(report['parallel_entry'])
    if report['timing'] == _timing('native'):
        timer = report['native_timer']
        if (type(timer['abi']) is not int or timer['abi'] != 1 or timer['clock'] != 'CLOCK_MONOTONIC_RAW'
                or type(timer['path']) is not str or not timer['path']):
            raise ValueError('invalid native timer evidence')
        _digest(timer['sha256'])
    elif 'native_timer' in report: raise ValueError('checked timing cannot contain native timer evidence')
    requested, completed = _integer(report['rounds_requested'], 2), _integer(report['rounds_completed'], 2)
    repetitions = _integer(report['repetitions'], 1)
    _integer(report['warmups'])
    maximum = _integer(report['max_candidates'], 1)
    limit = _integer(report['workspace_limit'])
    _number(report['rtol'])
    _number(report['atol'])
    _number(report['max_seconds'], positive=True)
    _number(report['elapsed_seconds'])
    if completed > requested or report['time_budget'] != 'soft-between-compilations-and-complete-rounds':
        raise ValueError('invalid group measurement budget')
    ctx = report['context']
    group = KernelGroup.from_json(_json(ctx['group']))
    if not group.is_concrete: raise ValueError('group report must contain concrete shapes')
    if type(ctx['environment']) is not dict or not ctx['environment']: raise ValueError('missing environment')
    if type(ctx['toolchain']) is not dict or not ctx['toolchain']: raise ValueError('missing toolchain')
    if type(ctx['package']) is not dict or not ctx['package']: raise ValueError('missing package identity')
    for name, digest in ctx['package'].items():
        if type(name) is not str or not name: raise ValueError('invalid package identity')
        _digest(digest)
    if any(type(ctx[n]) is not str for n in ('host', 'system')): raise ValueError('invalid host identity')
    if _json(Target(**ctx['target']).to_dict()) != _json(ctx['target']): raise ValueError('invalid target identity')
    if ctx['cpus'] is not None and (type(ctx['cpus']) is not list
            or any(type(i) is not int or i < 0 for i in ctx['cpus']) or ctx['cpus'] != sorted(set(ctx['cpus']))):
        raise ValueError('invalid caller CPU affinity')
    if type(ctx['key_inputs']) is not list or len(ctx['key_inputs']) != len(group.kernels):
        raise ValueError('invalid group input keys')
    for kernel, keys in zip(group.kernels, ctx['key_inputs']):
        nodes = {n.attr('name'): n for n in kernel.inputs}
        if type(keys) is not dict or set(keys) - set(nodes): raise ValueError('unknown group input key')
        for name, record in keys.items():
            dtype = np.dtype(nodes[name].dtype.numpy_name)
            if (nodes[name].shape or dtype.kind not in 'biuf' or set(record) != {'dtype', 'bytes'}
                    or record['dtype'] != dtype.str or type(record['bytes']) is not str
                    or len(record['bytes']) != 2*dtype.itemsize
                    or any(c not in '0123456789abcdef' for c in record['bytes'])
                    or not np.isfinite(np.frombuffer(bytes.fromhex(record['bytes']), dtype)).all()):
                raise ValueError('invalid group scalar input key')
    workers = len(ctx['pool_cpus'])
    if workers < 1 or len(set(ctx['pool_cpus'])) != workers or any(type(i) is not int or i < 0 for i in ctx['pool_cpus']):
        raise ValueError('invalid group pool CPUs')
    aliases, poison, minimum_snapshots, maximum_snapshots, modified_names = _binding_contract(group, ctx)
    state = report['state_policy']
    mutable = any(modified_names)
    protocol = 'reset-writable-views-before-batch-v2' if mutable else 'reset-output-views-before-batch-v1'
    snapshots = _integer(state['snapshot_bytes'])
    if (state['protocol'] != protocol
            or (mutable and _json(state.get('modified_inputs')) != _json(modified_names))
            or (not mutable and 'modified_inputs' in state)
            or _json(state['references']) != _json(sorted({1, repetitions}))
            or state['input_output_aliases'] is not aliases
            or state['reset_timed'] is not False or state['repetitions_are_consecutive'] is not True
            or _json(state['poison_output_indices']) != _json(poison)
            or not minimum_snapshots <= snapshots <= maximum_snapshots
            or snapshots > _integer(state['snapshot_limit'])):
        raise ValueError('invalid group state/reset contract')
    storage = report['workspace_policy']
    capacity = _integer(storage['capacity_bytes'])
    if (set(storage) != {'mode', 'capacity_bytes'} or storage['mode'] not in ('shared-automatic', 'shared-caller')
            or capacity > limit or _integer(report['retained_workspace_bytes']) != capacity):
        raise ValueError('invalid shared group workspace contract')
    rows = report['candidates']
    if type(rows) is not list or not rows: raise ValueError('missing group candidates')
    configs, measured, inspected_sizes = [], [], []
    for i, row in enumerate(rows):
        if _integer(row['index']) != i: raise ValueError('invalid group candidate indices')
        cfg = row['configuration']
        config = GroupScheduleConfig(tuple(Schedule(**s) for s in cfg['schedules']), cfg['backend'], cfg['policy'])
        if (_json(config.to_dict()) != _json(cfg) or len(config.schedules) != len(group.kernels)
                or any(s.threads not in (1, workers) for s in config.schedules)):
            raise ValueError('invalid group candidate configuration')
        configs.append(config)
        status = row['status']
        if status not in ('measured', 'binary-equivalent', 'budget-skipped', 'workspace-skipped', 'unsupported'):
            raise ValueError('unfinished group candidate')
        if type(row['build_attempted']) is not bool: raise ValueError('invalid candidate build flag')
        if i >= maximum and (status != 'budget-skipped' or row['build_attempted'] or 'preflight' in row):
            raise ValueError('group candidate exceeds search budget')
        if 'preflight' in row:
            data = row['preflight']
            estimate = GroupCompilationEstimate(tuple(CompilationEstimate(**m) for m in data['members']),
                tuple(data['workspace_offsets']), data['workspace_bytes'], data['workers'])
            if (_json(estimate.to_dict()) != _json(data) or len(estimate.members) != len(group.kernels)
                    or estimate.workers != workers or _integer(row['workspace_bytes']) != estimate.workspace_bytes):
                raise ValueError('invalid group resource estimate')
            _number(row['preflight_seconds'])
            if status != 'workspace-skipped': inspected_sizes.append(estimate.workspace_bytes)
        elif status in ('measured', 'binary-equivalent', 'workspace-skipped') or row['build_attempted']:
            raise ValueError('missing group preflight')
        if status == 'workspace-skipped':
            if row['build_attempted'] or row['workspace_bytes'] <= (limit if storage['mode']=='shared-automatic' else capacity):
                raise ValueError('invalid workspace rejection')
        if status == 'unsupported' and (type(row['reason']) is not str or not row['reason']):
            raise ValueError('missing unsupported-candidate reason')
        if status != 'measured':
            if row['samples_ns'] or 'median_ns' in row or 'p95_ns' in row:
                raise ValueError('unmeasured group has timing samples')
            if status != 'binary-equivalent': continue
        if not row['build_attempted'] or row['workspace_bytes'] > capacity:
            raise ValueError('measured group violates resource contract')
        _number(row['preparation_seconds'])
        if _json(row['dependency_plan']) != _json(ctx['dependency_plan']): raise ValueError('candidate dependency mismatch')
        if type(row['binaries']) is not list or (group.kernels and not row['binaries']):
            raise ValueError('missing group binary identities')
        for binary in row['binaries']:
            if type(binary['path']) is not str or not binary['path']: raise ValueError('missing binary path evidence')
            _digest(binary['sha256'])
        if status == 'binary-equivalent': continue
        values = row['samples_ns']
        if type(values) is not list or len(values) != completed: raise ValueError('incomplete group samples')
        for value in values: _number(value, positive=True)
        _number(row['median_ns'], positive=True)
        _number(row['p95_ns'], positive=True)
        if row['median_ns'] != statistics.median(values) or row['p95_ns'] != sorted(values)[math.ceil(completed*.95)-1]:
            raise ValueError('group summary disagrees with samples')
        measured.append(i)
    from .group_equivalence import validate_group_equivalence
    validate_group_equivalence(report)
    if len({_json(c.to_dict()) for c in configs}) != len(configs): raise ValueError('duplicate group configurations')
    for member in range(len(group.kernels)): _validate_numerics(c.schedules[member] for c in configs)
    if storage['mode'] == 'shared-automatic' and capacity != max(inspected_sizes, default=0):
        raise ValueError('automatic group scratch differs from inspected candidates')
    if not measured or _json(report['order']) != _json([
            [measured[i] for i in report_order(report, len(measured), r)] for r in range(completed)]):
        raise ValueError('incomplete or reordered group paired rounds')
    selected = min(measured, key=lambda i: (rows[i]['median_ns'], i))
    if 'selection_policy' in report:
        policy = ConfirmationPolicy(**report['selection_policy'])
        policy.validate_space(len(rows), maximum)
        confirm = report['confirmation']
        if (policy.reference_index not in measured or _integer(confirm['candidate_index']) != selected
                or _integer(confirm['reference_index']) != policy.reference_index):
            raise ValueError('group confirmation selection mismatch')
        samples = confirm['samples_ns']
        if set(samples) != {'reference', 'candidate'}: raise ValueError('invalid confirmation samples')
        summary = confirmation_summary(**samples, policy=policy)
        status = 'complete' if summary['complete'] else 'budget-exhausted'
        if selected == policy.reference_index:
            status = 'same-as-reference'
            if samples['reference']: raise ValueError('reference confirmed against itself')
        if (confirm['status'] != status or _json(confirm['summary']) != _json(summary)
                or confirm['order'] != [confirmation_order(i) for i in range(len(samples['reference']))]):
            raise ValueError('invalid group confirmation evidence')
        if not summary['accepted']: selected = policy.reference_index
    elif 'confirmation' in report: raise ValueError('confirmation has no policy')
    if _integer(report['selected']) != selected: raise ValueError('group winner disagrees with measurements')
    if context is not None and _json(context) != _json(ctx): raise ValueError('group tuning context mismatch')
    return report


def load_group_tuning_report(path, *, context=None):
    envelope = json.loads(Path(path).read_text(encoding='utf-8'))
    try:
        if hashlib.sha256(_json(envelope['report']).encode()).hexdigest() != _digest(envelope['sha256']):
            raise ValueError('group report checksum mismatch')
        return validate_group_report(envelope['report'], context=context)
    except (KeyError, TypeError) as error:
        raise ValueError('malformed group report envelope') from error


def _request_identity(context, configs, state, settings, storage):
    search = {k: settings[k] for k in _OPTIONS}
    search['max_seconds'] = float(search['max_seconds'])
    return dict(format='aks-group-policy', version=1, context=context,
        configurations=[c.to_dict() for c in configs], search=search, state_policy=state,
        rtol=float(settings['rtol']), atol=float(settings['atol']),
        timing=_timing(settings['objective']), parallel_entry=settings['parallel_entry'],
        selection_policy=settings['policy'].to_dict() if settings['policy'] is not None else None,
        workspace_policy=storage)


def request_key(request):
    storage = None if request.storage is None else dict(mode='shared-caller', capacity_bytes=request.workspace.nbytes)
    data = _request_identity(request.context, request.configs, request.state.report, request.settings, storage)
    return hashlib.sha256(_json(data).encode()).hexdigest()


def report_key(report):
    validate_group_report(report)
    configs = tuple(GroupScheduleConfig(tuple(Schedule(**s) for s in row['configuration']['schedules']),
        row['configuration']['backend'], row['configuration']['policy']) for row in report['candidates'])
    settings = {k: report['rounds_requested' if k=='rounds' else k] for k in _OPTIONS}
    settings.update(rtol=report['rtol'], atol=report['atol'], parallel_entry=report['parallel_entry'],
                    objective='native' if report['timing']==_timing('native') else 'checked',
                    policy=ConfirmationPolicy(**report['selection_policy']) if 'selection_policy' in report else None)
    storage = report['workspace_policy'] if report['workspace_policy']['mode']=='shared-caller' else None
    data = _request_identity(report['context'], configs, report['state_policy'], settings, storage)
    return hashlib.sha256(_json(data).encode()).hexdigest()


def _restore_group_request(report, request):
    if report_key(report) != request_key(request):
        raise ValueError('group tuning context, approved configurations or search contract mismatch')
    state, pool, compiler = request.state, request.pool, request.compiler
    settings, row = request.settings, report['candidates'][report['selected']]
    config = request.configs[report['selected']]
    request.check_context()
    capacity = report['workspace_policy']['capacity_bytes']
    workspace = request.workspace if request.workspace is not None else np.empty(capacity, 'u1')
    estimate = compiler.inspect_group(state.group, schedules=config.schedules, backend=config.backend,
                                      target=request.target, workers=len(pool.cpus))
    if _json(estimate.to_dict()) != _json(row['preflight']): raise ValueError('restored group source/resource mismatch')
    executable = compiler.build_group(state.group, schedules=config.schedules, backend=config.backend,
        target=request.target, pool=pool, workspace_limit=capacity)
    if executable.estimate != estimate: raise ValueError('restored group compilation disagrees with inspection')
    if [b['sha256'] for b in _binaries(executable)] != [b['sha256'] for b in row['binaries']]:
        raise ValueError('restored group binary identity mismatch')
    if 'execution_identity' in row:
        from .group_equivalence import group_execution_identity
        if group_execution_identity(config, executable, _binaries(executable)) != row['execution_identity']:
            raise ValueError('restored group execution identity mismatch')
    call = executable.prepare(state.inputs, outputs=state.outputs, workspace=workspace,
        dependencies=state.dependencies, policy=config.policy, **_parallel_entry(settings['parallel_entry']))
    if call.dependency_plan != state.plan: raise ValueError('restored group dependencies changed')
    try:
        for count in sorted({1, settings['repetitions']}):
            request.check_context()
            state.reset()
            for _ in range(count): call()
            state.validate(count, settings['rtol'], settings['atol'])
            request.check_context()
        return GroupTuningResult(call, config, report, reused=True)
    finally:
        state.restore()


def restore_group_tuning(path, group, inputs, configurations, **options):
    """Restore caller-approved configurations; report paths are never loaded."""
    report = load_group_tuning_report(path)
    return _restore_group_request(report, _group_request(group, inputs, configurations, **options))
