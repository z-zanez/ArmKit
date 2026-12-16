"""Checksummed placement policies; reports cannot supply executable paths."""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics

import numpy as np

from .async_runtime import AsyncRuntime
from .memory import NumaBufferPool
from .ir import Kernel
from .parallel import ParallelExecutable
from .runtime import file_hash
from .target import Target
from .transfer import TransferPlacement
from .tuning import (_buffers, _check_input_keys, _input_keys, _json, _package_identity,
                     _poison, _validate)
from .tuning_selection import ConfirmationPolicy, confirmation_order, confirmation_summary
from .tuning_workspace import workspace_policy


def placement_context(executable, inputs, outputs, runtime, memory_pool, workspace,
                      environment, rtol, atol, limit, key_inputs, *, state=None):
    def descriptor(a): return dict(shape=list(a.shape), strides=list(a.strides), dtype=a.dtype.str)
    parallel = type(executable) is ParallelExecutable
    children = tuple(dict.fromkeys(executable.artifact_children)) if parallel else (executable,)
    identities = {id(c): dict(sha256=file_hash(c.library), metadata=c.metadata) for c in children}
    plan = None
    if parallel:
        # The full ordered child list matters; filenames and thread IDs do not.
        plan = dict(executable.metadata,
                    children=[identities[id(c)]['sha256'] for c in executable.children])
    context = json.loads(_json(dict(
        kernel=executable.kernel.to_dict(include_sources=False),
        binaries=list(identities.values()), parallel_plan=plan,
        workspace_bytes=executable.workspace_bytes, package=_package_identity(),
        target=Target.host().to_dict(), system=platform.system(), machine=platform.machine(),
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        service_cpus={lane: worker['cpu'] for lane, worker in runtime.workers.items()},
        compute_pool=None if not parallel else dict(cpus=list(executable.pool.cpus),
            target=executable.pool.target.to_dict(), sha256=file_hash(executable.pool.library)),
        inputs={name: descriptor(a) for name, a in inputs.items()}, outputs=[descriptor(a) for a in outputs],
        workspace=descriptor(workspace) if workspace is not None else None,
        environment=environment, rtol=float(rtol), atol=float(atol), key_inputs=_input_keys(inputs, key_inputs),
        memory_node=memory_pool.allocator.node, page_bytes=memory_pool.allocator._page_size,
        allocator_budget=memory_pool.allocator.budget_bytes, pool_limit=limit,
        queue_capacity=runtime._capacity, entry='python-ctypes-async',
    )))
    from .tuning_state import extend_context
    return extend_context(context, state)


def _require(condition, message):
    if not condition: raise ValueError('invalid placement report: ' + message)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _size(descriptor):
    shape = descriptor['shape']
    _require(type(shape) is list and all(type(d) is int and d >= 0 for d in shape), 'shape')
    dtype = np.dtype(descriptor['dtype'])
    _require(not dtype.hasobject and dtype.itemsize > 0, 'dtype')
    return math.prod(shape) * dtype.itemsize


def _validate_report(report, *, joint=False):
    _require(report['schema'] == ('aks-joint-transfer-tuning-v1' if joint else 'aks-transfer-tuning-v2'),
             'only joint schema v1 is restorable' if joint else 'only schema v2 is restorable')
    _require(report['timing'] == 'async-submit-to-completion-host-wall-ns'
             and report['preparation'] == 'sequential-reprepare-and-warm', 'timing boundary')
    contexts = report['contexts'] if joint else [report['context']]
    _require(type(contexts) is list and contexts, 'executable contexts')
    for context in contexts:
        from .tuning_state import validate_state_report
        state_report = dict(context=context, repetitions=1)
        if 'state_policy' in report: state_report['state_policy'] = report['state_policy']
        validate_state_report(state_report)
        for name in ('kernel', 'inputs', 'outputs', 'workspace', 'environment', 'rtol', 'atol',
                     'memory_node', 'page_bytes', 'allocator_budget', 'pool_limit', 'queue_capacity'):
            _require(_json(context[name]) == _json(report[name]) or
                     (name in ('rtol', 'atol') and context[name] == report[name]), 'context ' + name)
        _require({lane: row['cpu'] for lane, row in report['workers'].items()} == context['service_cpus'], 'service CPUs')
        if joint:
            for name in ('package', 'target', 'system', 'machine', 'affinity', 'key_inputs', 'entry'):
                _require(context[name] == contexts[0][name], 'joint context ' + name)
            _require(type(context['workspace_bytes']) is int and context['workspace_bytes'] >= 0, 'workspace bytes')
            if context['workspace'] is not None:
                _require(_size(context['workspace']) >= context['workspace_bytes'], 'caller scratch capacity')
    context = contexts[0]
    modified = report.get('state_policy', {}).get('modified_inputs', [[]])[0]
    if not joint:
        _require([{k: b[k] for k in ('sha256', 'metadata')} for b in report['binaries']] == context['binaries'], 'binaries')
        pool = context['compute_pool']
        _require(report['compute_pool_cpus'] == ([] if pool is None else pool['cpus']), 'compute CPUs')
    for name, minimum in (('rounds', 2), ('common_rounds', 2), ('repetitions', 1),
                          ('warmups', 0), ('max_candidates', 1), ('page_bytes', 1),
                          ('allocator_budget', 1), ('pool_limit', 0), ('queue_capacity', 1)):
        _require(type(report[name]) is int and report[name] >= minimum, name)
    for name in ('rtol', 'atol', 'elapsed_seconds'):
        _require(type(report[name]) in (int, float) and math.isfinite(report[name]) and report[name] >= 0, name)
    _require(_positive(report['max_seconds']), 'time budget')
    common = report['common_rounds']
    _require(common <= report['rounds'] and report['pool_limit'] <= report['allocator_budget'], 'budget')
    rows, ranked = report['candidates'], report['ranked_indices']
    _require(type(rows) is list and rows and type(ranked) is list and ranked, 'ranked candidates')
    _require(all(type(i) is int and 0 <= i < len(rows) for i in ranked)
             and ranked == sorted(set(ranked)), 'ranked indices')
    page = report['page_bytes']
    rounded = lambda size: ((size + page - 1) // page) * page
    names = tuple(n.attr('name') for n in Kernel.from_json(_json(context['kernel'])).inputs)
    # Match the executable's recorded input order, including unused inputs.
    _require(set(names) == set(report['inputs']), 'input names')
    placements, referenced_contexts = set(), set()
    for index, row in enumerate(rows):
        _require(type(row['index']) is int and row['index'] == index, 'candidate index')
        if joint:
            eindex = row['executable_index']
            _require(type(eindex) is int and 0 <= eindex < len(contexts), 'executable index')
            context = contexts[eindex]
            referenced_contexts.add(eindex)
        p = row['placement']
        placement = TransferPlacement(tuple(p['inputs']), tuple(p['outputs']), p['workspace'])
        _require(set(placement.inputs) <= set(names)
                 and all(i < len(report['outputs']) for i in placement.outputs), 'placement bounds')
        key = (frozenset(placement.inputs), frozenset(placement.outputs), placement.workspace)
        if joint: key = (_json(context), key)
        _require(key not in placements, 'duplicate placements')
        placements.add(key)
        sizes = [_size(report['inputs'][n]) for n in placement.inputs]
        sizes += [_size(report['outputs'][i]) for i in placement.outputs]
        capacity = sum(rounded(size) for size in sizes)
        if placement.workspace == 'pool': capacity += rounded(context['workspace_bytes'])
        else: _require(context['workspace'] is not None, 'missing caller scratch')
        writebacks = [_size(report['inputs'][n]) for n in placement.inputs if n in modified]
        _require(row['pool_bytes'] == capacity and row['copy_bytes'] == sum(sizes) + sum(writebacks)
                 and row['operation_count'] == len(sizes) + len(writebacks) + 1, 'capacity or copy count')
        samples = row['samples_ns']
        _require(type(samples) is list and len(samples) <= report['rounds'] and all(_positive(v) for v in samples), 'samples')
        visits = row['visits']
        _require(type(visits) is list, 'visits')
        for visit in visits:
            _require(visit['phase'] in ('admission', 'search', 'confirmation')
                     and visit['status'] in ('preparing', 'validating', 'measuring', 'passed'), 'visit phase/state')
            _require(type(visit['samples_ns']) is list and len(visit['samples_ns']) <= report['repetitions']
                     and all(_positive(v) for v in visit['samples_ns']), 'raw samples')
            if visit['status'] == 'passed':
                _require(len(visit['samples_ns']) == (0 if visit['phase'] == 'admission' else report['repetitions']), 'sample count')
        search = [v for v in visits if v['phase'] == 'search' and v['status'] == 'passed']
        _require(samples == [statistics.mean(v['samples_ns']) for v in search], 'round means')
        _require(row['status'] in ('measured', 'memory-skipped', 'capacity-skipped', 'budget-skipped', 'incorrect'), 'candidate status')
        if index in ranked:
            _require(index < report['max_candidates'] and len(samples) >= common
                     and capacity <= report['pool_limit'] and row['operation_count'] <= report['queue_capacity'], 'rank eligibility')
            _require(visits and visits[0] == dict(phase='admission', samples_ns=[], status='passed'), 'initial correctness')
            _require(row['median_ns'] == statistics.median(samples[:common])
                     and row['p95_ns'] == float(np.percentile(samples[:common], 95)), 'summary statistics')
        else:
            _require(row['status'] != 'measured', 'omitted measured candidate')
    if joint: _require(referenced_contexts == set(range(len(contexts))), 'unused executable context')
    _require(min(len(rows[i]['samples_ns']) for i in ranked) == common, 'common rounds')
    proposed = min(ranked, key=lambda i: (rows[i]['median_ns'], i))
    _require(type(report['proposed_index']) is int and report['proposed_index'] == proposed, 'proposed winner')
    selected = proposed
    if 'confirmation' in report:
        confirm = report['confirmation']
        policy = ConfirmationPolicy(**confirm['policy'])
        policy.validate_space(len(rows), report['max_candidates'])
        ref = policy.reference_index
        _require(ref in ranked and rows[ref]['status'] == 'measured', 'confirmation reference')
        a, b, visits = confirm['reference_ns'], confirm['candidate_ns'], confirm['visits']
        if proposed == ref:
            _require(not a and not b and not visits and confirm['reason'] == 'reference-is-search-winner', 'reference-only confirmation')
        else:
            summary = confirmation_summary(a, b, policy)
            _require(summary == confirm['summary'], 'confirmation summary')
            _require(2 * len(a) <= len(visits) <= 2 * len(a) + 2, 'confirmation visits')
            _require(len(visits) <= 2 * policy.rounds, 'confirmation budget')
            if len(visits) > 2 * len(a):
                _require(visits[-1]['ns'] is None, 'incomplete confirmation must end with failure')
            for i, visit in enumerate(visits):
                turn, slot = divmod(i, 2)
                role = confirmation_order(turn)[slot]
                _require(visit['round'] == turn and visit['role'] == role
                         and visit['index'] == (ref if role == 'reference' else proposed), 'confirmation order')
                if turn < len(a):
                    _require(visit['ns'] == (a if role == 'reference' else b)[turn], 'confirmation pair')
                else:
                    _require(visit['ns'] is None or _positive(visit['ns']), 'partial confirmation')
            for index, role in ((ref, 'reference'), (proposed, 'candidate')):
                attempts = [v for v in rows[index]['visits'] if v['phase'] == 'confirmation']
                records = [v for v in visits if v['role'] == role]
                _require(len(attempts) == len(records), 'confirmation attempt count')
                for attempt, record in zip(attempts, records):
                    if record['ns'] is not None:
                        _require(attempt['status'] == 'passed' and statistics.mean(attempt['samples_ns']) == record['ns'], 'confirmation mean')
                    else: _require(attempt['status'] != 'passed', 'failed confirmation')
            selected = proposed if summary['accepted'] and len(visits) == 2 * len(a) else ref
    else:
        _require(all(rows[i]['status'] == 'measured' for i in ranked), 'failed ranked candidate')
    _require(type(report['selected_index']) is int and report['selected_index'] == selected
             and rows[selected]['status'] == 'measured', 'selected winner')
    _require(report['retained_pool_bytes'] == rows[selected]['pool_bytes'], 'retained capacity')
    return report


def validate_transfer_report(report):
    """Validate detached JSON evidence without executing or loading its contents."""
    try:
        return _validate_report(json.loads(_json(report)))
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError('malformed placement report') from error


def save_transfer_report(path, report):
    _save_report(path, report, validate_transfer_report)


def _save_report(path, report, validator):
    report = validator(report)
    envelope = dict(report=report, sha256=hashlib.sha256(_json(report).encode()).hexdigest())
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(envelope, stream, indent=2, allow_nan=False)
        stream.write('\n')


def load_transfer_report(path):
    """Read bounded JSON data only; never load the recorded library filenames."""
    return _load_report(path, validate_transfer_report)


def _load_report(path, validator):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result: raise ValueError('duplicate report key')
            result[key] = value
        return result
    with Path(path).open('rb') as stream: data = stream.read((64 << 20) + 1)
    if len(data) > (64 << 20): raise ValueError('placement report exceeds 64 MiB')
    envelope = json.loads(data, object_pairs_hook=pairs)
    if not isinstance(envelope, dict) or set(envelope) != {'report', 'sha256'}:
        raise ValueError('invalid placement report envelope')
    if hashlib.sha256(_json(envelope['report']).encode()).hexdigest() != envelope['sha256']:
        raise ValueError('placement report checksum mismatch')
    return validator(envelope['report'])


def validate_joint_transfer_report(report):
    """Validate candidate-specific capacities and one common joint ranking."""
    try:
        return _validate_report(json.loads(_json(report)), joint=True)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError('malformed joint placement report') from error


def save_joint_transfer_report(path, report):
    _save_report(path, report, validate_joint_transfer_report)


def load_joint_transfer_report(path):
    """Load checked JSON evidence only, never executable code or report paths."""
    return _load_report(path, validate_joint_transfer_report)


def restore_joint_transfer(path, candidates, inputs, *, runtime, memory_pool, outputs,
                           reference, rtol, atol, environment, workspace=None,
                           pool_limit=None, key_inputs=(), input_reference=None, snapshot_limit=1 << 30):
    """Restore the winner from caller-supplied candidates, without search/timing.

    Candidate order may change and a caller may supply only the saved choice.
    Exactly one approved choice must match the saved executable and placement
    context. Other candidates are never prepared or executed.
    """
    from .placement_tuning import TransferCandidate, _transfer_state
    report = load_joint_transfer_report(path)
    candidates = tuple(candidates)
    if not candidates or any(type(c) is not TransferCandidate for c in candidates):
        raise TypeError('a nonempty sequence of TransferCandidate is required')
    with _transfer_state(candidates[0].executable, inputs, outputs, reference, runtime,
                         input_reference, snapshot_limit, key_inputs) as state:
        if (None if state is None else state.report) != report.get('state_policy'):
            raise ValueError('placement state/reset contract mismatch')
        return _restore_joint_report(report, candidates, inputs, runtime=runtime, memory_pool=memory_pool,
            outputs=outputs, reference=reference, rtol=rtol, atol=atol, environment=environment,
            workspace=workspace, pool_limit=pool_limit, key_inputs=key_inputs, state=state)


def _restore_joint_report(report, candidates, inputs, *, runtime, memory_pool, outputs,
                          reference, rtol, atol, environment, workspace, pool_limit, key_inputs, state):
    from .placement_tuning import JointTransferTuningResult, _prepare_search
    inputs, refs, key_inputs = dict(inputs), tuple(reference), tuple(key_inputs)
    outputs = None if outputs is None else tuple(outputs)
    row = report['candidates'][report['selected_index']]
    context = report['contexts'][row['executable_index']]
    saved = row['placement']
    placement = TransferPlacement(tuple(saved['inputs']), tuple(saved['outputs']), saved['workspace'])
    matches = []
    for candidate in candidates:
        executable = candidate.executable
        if executable.kernel.to_dict(include_sources=False) != context['kernel']:
            raise ValueError('joint candidates must implement the saved kernel')
        _, inputs, outputs, refs, _, limit, environment = _prepare_search(
            executable, inputs, runtime=runtime, memory_pool=memory_pool, outputs=outputs,
            reference=refs, rtol=rtol, atol=atol, environment=environment,
            workspace=workspace, placements=(candidate.placement,), pool_limit=pool_limit,
            key_inputs=key_inputs, state=state)
        if type(executable) is ParallelExecutable: runtime._check_pool(executable.pool)
        if candidate.placement == placement and placement_context(
                executable, inputs, outputs, runtime, memory_pool, workspace,
                environment, rtol, atol, limit, key_inputs, state=state) == context:
            matches.append(candidate)
    if len(matches) != 1:
        raise ValueError('saved joint choice requires exactly one caller-approved context match')
    candidate = matches[0]
    plan = _restore_choice(candidate.executable, placement, row, context, inputs, outputs, refs,
        runtime=runtime, memory_pool=memory_pool, workspace=workspace, rtol=rtol, atol=atol,
        environment=environment, limit=limit, key_inputs=key_inputs, state=state)
    return JointTransferTuningResult(candidate, plan, runtime, report, reused=True)


def restore_transfer(path, executable, inputs, *, runtime, memory_pool, outputs, reference,
                     rtol, atol, environment, workspace=None, placements=None,
                     pool_limit=None, key_inputs=(), input_reference=None, snapshot_limit=1 << 30):
    """Restore only a caller-approved placement; recheck current inputs, no timing."""
    return _restore_transfer_report(load_transfer_report(path), executable, inputs,
        runtime=runtime, memory_pool=memory_pool, outputs=outputs, reference=reference,
        rtol=rtol, atol=atol, environment=environment, workspace=workspace,
        placements=placements, pool_limit=pool_limit, key_inputs=key_inputs,
        input_reference=input_reference, snapshot_limit=snapshot_limit)


def _restore_transfer_report(report, executable, inputs, *, runtime, memory_pool, outputs,
                             reference, rtol, atol, environment, workspace=None,
                             placements=None, pool_limit=None, key_inputs=(),
                             input_reference=None, snapshot_limit=1 << 30):
    from .placement_tuning import _transfer_state
    report = validate_transfer_report(report)
    with _transfer_state(executable, inputs, outputs, reference, runtime,
                         input_reference, snapshot_limit, key_inputs) as state:
        if (None if state is None else state.report) != report.get('state_policy'):
            raise ValueError('placement state/reset contract mismatch')
        return _restore_bound_transfer(report, executable, inputs, runtime=runtime, memory_pool=memory_pool,
            outputs=outputs, reference=reference, rtol=rtol, atol=atol, environment=environment,
            workspace=workspace, placements=placements, pool_limit=pool_limit, key_inputs=key_inputs, state=state)


def _restore_bound_transfer(report, executable, inputs, *, runtime, memory_pool, outputs,
                            reference, rtol, atol, environment, workspace, placements, pool_limit, key_inputs, state):
    from .placement_tuning import _executable, _resolve, transfer_candidates, TransferTuningResult
    report = validate_transfer_report(report)
    executable = _executable(executable)
    if not isinstance(runtime, AsyncRuntime) or not isinstance(memory_pool, NumaBufferPool):
        raise TypeError('restoration requires AsyncRuntime and NumaBufferPool')
    for name, value in (('rtol', rtol), ('atol', atol)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if not isinstance(environment, dict) or not environment: raise ValueError('nonempty environment required')
    from .tuning_state import buffers, references
    kernel, inputs, outputs, refs = (_buffers(executable.kernel, inputs, outputs, reference)
                                    if state is None else buffers(state))
    all_refs = refs if state is None else references(state)
    if kernel.digest != executable.kernel.digest: raise ValueError('specialization mismatch')
    if any(not a.flags.c_contiguous for a in (*inputs.values(), *outputs)):
        raise ValueError('transfer restoration requires contiguous buffers')
    if workspace is not None:
        if type(workspace) is not np.ndarray: raise TypeError('workspace must be a plain NumPy array')
        workspace_policy(workspace, inputs, (*outputs, *all_refs), workspace.nbytes)
        if workspace.nbytes < executable.workspace_bytes: raise ValueError('caller workspace is too small')
    limit = memory_pool.allocator.budget_bytes if pool_limit is None else pool_limit
    if type(limit) is not int or not 0 <= limit <= memory_pool.allocator.budget_bytes:
        raise ValueError('pool_limit must be within allocator budget')
    runtime.synchronize(0)
    if memory_pool.stats['closed']: raise RuntimeError('buffer pool is closed')
    context = placement_context(executable, inputs, outputs, runtime, memory_pool, workspace,
                                environment, rtol, atol, limit, key_inputs, state=state)
    if context != report['context']:
        raise ValueError('placement context mismatch; explicitly choose a policy for these conditions')
    candidates = tuple(_resolve(p, executable) for p in (
        transfer_candidates(executable, caller_workspace=workspace is not None) if placements is None else placements))
    row = report['candidates'][report['selected_index']]
    saved = row['placement']
    placement = TransferPlacement(tuple(saved['inputs']), tuple(saved['outputs']), saved['workspace'])
    if placement not in candidates: raise ValueError('saved placement is not caller-approved')
    plan = _restore_choice(executable, placement, row, context, inputs, outputs, refs,
        runtime=runtime, memory_pool=memory_pool, workspace=workspace, rtol=rtol, atol=atol,
        environment=environment, limit=limit, key_inputs=key_inputs, state=state)
    return TransferTuningResult(plan, runtime, report, reused=True)


def _restore_choice(executable, placement, row, context, inputs, outputs, refs, *,
                    runtime, memory_pool, workspace, rtol, atol, environment, limit, key_inputs, state=None):
    available = memory_pool.allocator.budget_bytes - memory_pool.allocator.used_bytes + memory_pool.stats['cached_bytes']
    if row['pool_bytes'] > min(limit, available): raise MemoryError('saved placement exceeds current pool headroom')
    plan = executable.prepare_transfer(memory_pool, outputs=outputs, placement=placement,
        workspace=workspace if placement.workspace == 'caller' else None, **inputs)
    if state is None: _poison(outputs, refs)
    else: state.reset()
    _poison(plan._call.outputs, refs)
    run = runtime.submit_transfer(plan)
    try: run.wait()
    except BaseException:
        run.cancel()
        run.wait()
        raise
    if state is None: _validate(outputs, refs, rtol, atol)
    else: state.validate(1, rtol, atol)
    _check_input_keys(context, inputs, key_inputs)
    if placement_context(executable, inputs, outputs, runtime, memory_pool, workspace,
                         environment, rtol, atol, limit, key_inputs, state=state) != context:
        raise ValueError('placement context changed during restoration')
    return plan
