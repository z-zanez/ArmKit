"""Data-only grid measurement validation and exact-context database keys."""

import hashlib
import math
import statistics

from .tuning import TuningConfig, _json, _timing, _validate_search
from .tuning_order import prepare_search_order
from .tuning_rounds import report_order
from .tuning_selection import ConfirmationPolicy, confirmation_order, confirmation_summary


def request_key(request):
    return hashlib.sha256(_json(dict(format='aks-grid-tuning', version=1, request=request)).encode()).hexdigest()


def report_key(report):
    validate_report(report)
    return request_key(report['request'])


def validate_report(report, *, context=None):
    try:
        return _validate(report, context=context)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError('invalid grid tuning report') from error


def _validate(report, *, context):
    if report.get('format') != 'aks-grid-tuning' or type(report.get('version')) is not int or report['version'] != 1:
        raise ValueError('unsupported grid tuning report')
    request, rows = report['request'], report['candidates']
    scope, search = request['context'], request['search']
    from .grid_context import validate_grid
    grid = validate_grid(tuple(scope['grid']))
    if not math.prod(grid) or scope['timing_scope'] != 'complete-source-grid-launch':
        raise ValueError('invalid grid timing scope')
    if context is not None and _json(scope) != _json(context):
        raise ValueError('grid tuning context mismatch')
    configs = tuple(TuningConfig.from_dict(c) for c in request['configurations'])
    from .grid_workers import validate_budgets
    budgets = validate_budgets(request)
    unique = tuple({_json(c.to_dict()): c for c in configs}.values())
    _validate_search(unique, rtol=search['rtol'], atol=search['atol'], environment=scope['environment'],
        **{k: search[k] for k in ('rounds', 'repetitions', 'warmups', 'max_candidates', 'workspace_limit', 'max_seconds')})
    if any(c.schedule.threads != 1 or (c.partition is not None and c.partition.vector_schedule.threads != 1) for c in configs):
        raise ValueError('grid candidates require serial per-program schedules')
    if report['timing'] != _timing(search['objective']): raise ValueError('grid timing objective mismatch')
    if search['objective'] == 'native':
        helper = report['native_timer']
        if (helper['abi'] != 1 or helper['clock'] != 'CLOCK_MONOTONIC_RAW' or
                type(helper['path']) is not str or not helper['path'] or
                type(helper['sha256']) is not str or len(helper['sha256']) != 64 or
                any(c not in '0123456789abcdef' for c in helper['sha256'])):
            raise ValueError('invalid grid native timer evidence')
    elif 'native_timer' in report: raise ValueError('native timer requires native objective')
    state = request['state_policy']
    if (type(state['snapshot_bytes']) is not int or type(search['snapshot_limit']) is not int or
            not 0 <= state['snapshot_bytes'] <= search['snapshot_limit'] or
            state['snapshot_limit'] != search['snapshot_limit'] or state['reset_timed'] is not False or
            state['repetitions_are_consecutive'] is not True or
            state['references'] != sorted({1, search['repetitions']}) or
            state['protocol'] not in ('reset-output-views-before-batch-v1', 'reset-writable-views-before-batch-v2',
                                      'reset-grid-views-before-batch-v1')):
        raise ValueError('invalid grid state restoration contract')
    if state['protocol'] == 'reset-grid-views-before-batch-v1':
        from .access import input_accesses
        from .ir import Kernel
        import numpy as np
        kernel = Kernel.from_json(_json(scope['kernel']))
        names = [r.name for r in input_accesses(kernel) if r.write]
        tensors = [*scope['outputs'], *(scope['inputs'][name] for name in names)]
        snapshot_bytes = 0
        for tensor in tensors:
            if (type(tensor['shape']) is not list or
                    any(type(n) is not int or n < 0 for n in tensor['shape'])):
                raise ValueError('invalid grid tensor shape')
            snapshot_bytes += math.prod(tensor['shape']) * np.dtype(tensor['dtype']).itemsize
        expected = dict(protocol='reset-grid-views-before-batch-v1', programs=math.prod(grid),
            references=sorted({1, search['repetitions']}), input_output_aliases=False,
            snapshot_bytes=snapshot_bytes, snapshot_limit=search['snapshot_limit'],
            reset_timed=False, repetitions_are_consecutive=True,
            poison_output_indices=list(range(len(kernel.outputs))), modified_inputs=names)
        if _json(state) != _json(expected):
            raise ValueError('invalid compact grid state restoration contract')
    if len(rows) != len(configs) or [row['index'] for row in rows] != list(range(len(configs))):
        raise ValueError('grid candidate indices do not match configurations')
    if [r['configuration'] for r in rows] != request['configurations']:
        raise ValueError('grid candidate configuration mismatch')
    if 'worker_budgets' in request and [r.get('workers') for r in rows] != budgets:
        raise ValueError('grid candidate worker budget mismatch')
    policy = None if search['policy'] is None else ConfirmationPolicy(**search['policy'])
    if policy is not None: policy.validate_space(len(configs), search['max_candidates'])
    order, allowed = prepare_search_order(None, len(configs), search['max_candidates'],
                                      None if policy is None else policy.reference_index)
    measured = [r for r in rows if r['status'] == 'measured']
    rounds = report['rounds_completed']
    if not measured or type(rounds) is not int or not 2 <= rounds <= search['rounds']:
        raise ValueError('no complete grid measurement rounds')
    if report['order'] != [[measured[i]['index'] for i in report_order(report, len(measured), r)] for r in range(rounds)]:
        raise ValueError('incomplete or reordered grid rounds')
    capacity = report['retained_workspace_bytes']
    if type(capacity) is not int or not 0 <= capacity <= search['workspace_limit']:
        raise ValueError('invalid grid workspace capacity')
    storage = request['workspace_policy']
    if storage is not None and storage != dict(mode='caller-shared', capacity_bytes=capacity):
        raise ValueError('grid caller workspace mismatch')
    for row in rows:
        if row['status'] not in ('measured', 'binary-equivalent', 'budget-skipped', 'workspace-skipped', 'unsupported'):
            raise ValueError('incomplete grid candidate')
        if row['status'] == 'workspace-skipped' and row['workspace_bytes'] <= (search['workspace_limit'] if storage is None else capacity):
            raise ValueError('grid workspace rejection mismatch')
        if row['status'] != 'measured':
            if row['samples_ns']: raise ValueError('unmeasured grid candidate has samples')
            continue
        if row['index'] not in allowed: raise ValueError('grid candidate exceeds search budget')
        values = row['samples_ns']
        if (len(values) != rounds or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values) or
                row['median_ns'] != statistics.median(values) or
                row['p95_ns'] != sorted(values)[math.ceil(len(values)*.95)-1]):
            raise ValueError('invalid grid measurement summary')
        if type(row['workspace_bytes']) is not int or not 0 <= row['workspace_bytes'] <= capacity:
            raise ValueError('grid workspace accounting mismatch')
    from .grid_equivalence import validate_grid_equivalence
    validate_grid_equivalence(report, budgets, order, allowed)
    selected = min(measured, key=lambda r: (r['median_ns'], r['index']))['index']
    if policy is not None:
        confirm = report['confirmation']
        if rows[policy.reference_index]['status'] != 'measured': raise ValueError('unmeasured grid reference candidate')
        if confirm['candidate_index'] != selected or confirm['reference_index'] != policy.reference_index:
            raise ValueError('grid confirmation candidate mismatch')
        samples = confirm['samples_ns']
        if set(samples) != {'reference', 'candidate'}: raise ValueError('invalid grid confirmation samples')
        summary = confirmation_summary(**samples, policy=policy)
        status = 'complete' if summary['complete'] else 'budget-exhausted'
        if selected == policy.reference_index:
            status = 'same-as-reference'
            if samples['reference']: raise ValueError('unexpected same-reference samples')
        if (confirm['order'] != [confirmation_order(i) for i in range(len(samples['reference']))] or
                confirm['status'] != status or _json(confirm['summary']) != _json(summary)):
            raise ValueError('grid confirmation evidence mismatch')
        if not summary['accepted']: selected = policy.reference_index
    elif 'confirmation' in report: raise ValueError('unexpected grid confirmation')
    if type(report['selected']) is not int or report['selected'] != selected:
        raise ValueError('grid winner does not match measurements')
    if report['release_accepted'] is not False or report['automatic_policy_changed'] is not False:
        raise ValueError('grid tuning cannot certify a release or change ordinary defaults')
    return report
