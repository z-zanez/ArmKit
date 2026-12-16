"""Correctness-checked whole-group measurement; never sum isolated kernel times."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
import statistics
import time

import numpy as np

from .group import KernelGroup
from .compilation_reuse import compilation_scope, emission_replay_scope
from .group_equivalence import group_execution_identity
from .group_schedule import GroupScheduleConfig
from .group_tuning_state import GroupTuningState, binding_layout
from .pool import NativePool
from .runtime import file_hash
from .tuning import (_json, _context, _check_context, _input_keys, _parallel_entry,
                     _timing, _validate_numerics)
from .tuning_order import prepare_search_order
from .tuning_progress import notify as _notify
from .tuning_rounds import paired_rounds
from .tuning_selection import ConfirmationPolicy, confirmation_order, confirmation_summary
from .tuning_workspace import workspace_policy


class GroupTuningResult:
    """Selected real graph and immutable evidence; no global dispatch changes."""

    def __init__(self, prepared, configuration, report, *, reused=False):
        self.prepared = prepared
        self.configuration = configuration
        self._text = _json(report)
        self.reused = reused

    @property
    def report(self): return json.loads(self._text)

    def __call__(self): return self.prepared()

    def save(self, path):
        envelope = dict(sha256=hashlib.sha256(self._text.encode()).hexdigest(), report=self.report)
        with Path(path).open('x', encoding='utf-8') as stream:
            json.dump(envelope, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')


def _search(group, configurations, pool, *, rtol, atol, environment, rounds, repetitions,
            warmups, max_candidates, workspace_limit, max_seconds, policy):
    if not isinstance(group, KernelGroup): raise TypeError('expected KernelGroup')
    if not isinstance(pool, NativePool): raise TypeError('group tuning requires an explicit NativePool')
    for name, value, minimum in (('rounds', rounds, 2), ('repetitions', repetitions, 1),
                                ('warmups', warmups, 0), ('max_candidates', max_candidates, 1),
                                ('workspace_limit', workspace_limit, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    for name, value in (('rtol', rtol), ('atol', atol), ('max_seconds', max_seconds)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if max_seconds == 0: raise ValueError('max_seconds must be positive')
    configs = tuple(configurations)
    if not configs or any(not isinstance(c, GroupScheduleConfig) for c in configs):
        raise ValueError('nonempty GroupScheduleConfig sequence required')
    if len({_json(c.to_dict()) for c in configs}) != len(configs):
        raise ValueError('duplicate group configurations')
    if any(len(c.schedules) != len(group.kernels) for c in configs):
        raise ValueError('one Schedule per group member required')
    for member in range(len(group.kernels)):
        _validate_numerics(c.schedules[member] for c in configs)
    if any(s.threads not in (1, len(pool.cpus)) for c in configs for s in c.schedules):
        raise ValueError('member threads must be one or match the shared pool worker budget')
    if not isinstance(environment, dict) or not environment:
        raise ValueError('record a nonempty environment description including memory placement')
    _json(environment)
    if policy is not None:
        if not isinstance(policy, ConfirmationPolicy): raise TypeError('expected ConfirmationPolicy')
        policy.validate_space(len(configs), max_candidates)
    return configs


def _binaries(executable):
    children = []
    for member in executable.children:
        children.extend(getattr(member, 'artifact_children', getattr(member, 'children', (member,))))
    return [dict(path=str(child.library), sha256=file_hash(child.library))
            for child in dict.fromkeys(children)]


@dataclass
class _GroupRequest:
    state: GroupTuningState
    configs: tuple
    compiler: object
    pool: NativePool
    target: object
    workspace: object
    storage: object
    context: dict
    check_context: object
    settings: dict


def _group_request(group, inputs, configurations, *, compiler, pool, reference, rtol, atol,
               environment, outputs=None, dependencies=(), target=None, rounds=8,
               repetitions=4, warmups=2, max_candidates=32, workspace_limit=1 << 30,
               snapshot_limit=1 << 30, workspace=None, max_seconds=300, policy=None,
               objective='native', parallel_entry='native', key_inputs=None, input_reference=None):
    """One validated binding/snapshot set shared by lookup, search and restore."""
    _timing(objective)
    _parallel_entry(parallel_entry)
    configs = _search(group, configurations, pool, rtol=rtol, atol=atol,
        environment=environment, rounds=rounds, repetitions=repetitions, warmups=warmups,
        max_candidates=max_candidates, workspace_limit=workspace_limit,
        max_seconds=max_seconds, policy=policy)
    state = GroupTuningState(group, inputs, outputs, reference, repetitions=repetitions,
                            dependencies=dependencies, snapshot_limit=snapshot_limit, input_reference=input_reference)
    group, inputs, outputs = state.group, state.inputs, state.outputs
    key_inputs = ((),) * len(inputs) if key_inputs is None else tuple(key_inputs)
    if len(key_inputs) != len(inputs): raise ValueError('one key_inputs tuple per member required')
    keys = [_input_keys(values, names) for values, names in zip(inputs, key_inputs)]
    from .graph import _overlap
    if any(_overlap(values[name], out) for values, names in zip(inputs, key_inputs)
           for name in names for out in state.writable_arrays):
        raise ValueError('key inputs cannot be modified through writable aliases')
    flat_inputs = {f'{i}:{n.attr("name")}': values[n.attr('name')]
                   for i, (k, values) in enumerate(zip(group.kernels, inputs)) for n in k.inputs}
    flat_refs = tuple(a for refs in (*state.references.values(), *state.input_references.values()) for a in refs)
    storage = workspace_policy(workspace, flat_inputs, (*state.flat_outputs, *flat_refs), workspace_limit)
    target = target or pool.target
    context = _context(compiler, target, pool, group, flat_inputs, state.flat_outputs, environment)
    context['group'] = context.pop('kernel')
    context.update(bindings=binding_layout((*state.flat_inputs, *state.flat_outputs)),
                   dependency_plan=state.plan.to_dict(), key_inputs=keys)

    def check_context():
        _check_context(context)
        state.check()
        if list(pool.cpus) != context['pool_cpus'] or pool.target != target:
            raise RuntimeError('pool placement or target changed during group tuning')
        if [_input_keys(v, n) for v, n in zip(inputs, key_inputs)] != keys:
            raise RuntimeError('key input changed during group tuning')

    check_context()
    settings = dict(rounds=rounds, repetitions=repetitions, warmups=warmups,
                    max_candidates=max_candidates, workspace_limit=workspace_limit,
                    max_seconds=max_seconds, rtol=rtol, atol=atol, policy=policy,
                    objective=objective, parallel_entry=parallel_entry)
    return _GroupRequest(state, configs, compiler, pool, target, workspace, storage,
                         context, check_context, settings)


def tune_group(group, inputs, configurations, **options):
    """Measure complete graphs on exclusive caller buffers and one shared pool.

    Compilation, reset and independent-reference checks are outside timing.
    Repacking, all member work and graph dispatch remain inside every repetition.
    References are nested per-member output tuples, or {1: ..., repetitions: ...}
    for dependent/in-place bindings. They describe end-of-graph values, not each
    member's transient outputs. Mutable inputs additionally require input_reference,
    a {count: per-member mapping} of final values for every modified input name.
    Each batch starts from identical saved writable
    views, then executes consecutive transitions without intermediate resets.
    Caller output and modified-input contents are restored on success or failure. The returned
    graph is a normal prepared executable, not a resetting/timing wrapper.
    """
    return _tune_group_request(_group_request(group, inputs, configurations, **options))


def _tune_group_request(request):
    with emission_replay_scope(request.compiler) as replay:
        return _tune_group_search(request, replay)


def _tune_group_search(request, replay):
    state, configs, compiler, pool = request.state, request.configs, request.compiler, request.pool
    target, workspace, storage = request.target, request.workspace, request.storage
    context, check_context, settings = request.context, request.check_context, request.settings
    group, inputs, outputs = state.group, state.inputs, state.outputs
    rounds, repetitions, warmups = (settings[n] for n in ('rounds', 'repetitions', 'warmups'))
    max_candidates, workspace_limit, max_seconds = (settings[n] for n in ('max_candidates', 'workspace_limit', 'max_seconds'))
    policy, objective, parallel_entry = (settings[n] for n in ('policy', 'objective', 'parallel_entry'))
    rtol, atol = settings['rtol'], settings['atol']
    timing, entry = _timing(objective), _parallel_entry(parallel_entry)
    check_context()
    start = time.perf_counter()
    expired = lambda: time.perf_counter() - start >= max_seconds
    order, allowed = prepare_search_order(None, len(configs), max_candidates,
                                          policy.reference_index if policy is not None else None)
    records = [dict(index=i, configuration=c.to_dict(), samples_ns=[], build_attempted=False)
               for i, c in enumerate(configs)]
    estimates = {}
    for i in order:
        row, config = records[i], configs[i]
        if i not in allowed or expired():
            row['status'] = 'budget-skipped'
            continue
        if any(s.output_layout == 'contiguous' and any(not a.flags.c_contiguous for a in out)
               for s, out in zip(config.schedules, outputs)):
            row.update(status='unsupported', reason='noncontiguous outputs require output_layout=strided')
            continue
        begin = time.perf_counter()
        _notify(i, 'preflight')
        try:
            with compilation_scope(compiler, max_entries=32, replay=replay):
                estimate = compiler.inspect_group(group, schedules=config.schedules, backend=config.backend,
                                                  target=target, workers=len(pool.cpus))
        except NotImplementedError as error:
            row.update(status='unsupported', reason=str(error))
            continue
        row.update(preflight=estimate.to_dict(), preflight_seconds=time.perf_counter()-begin,
                   workspace_bytes=estimate.workspace_bytes)
        capacity = workspace_limit if storage is None else storage['capacity_bytes']
        if estimate.workspace_bytes > capacity:
            row['status'] = 'workspace-skipped'
        else: estimates[i] = estimate
    if replay is not None:
        replay.collecting = False
    if storage is None:
        workspace = np.empty(max((e.workspace_bytes for e in estimates.values()), default=0), 'u1')
        storage = dict(mode='shared-automatic', capacity_bytes=workspace.nbytes)
    else:
        storage = dict(storage, mode='shared-caller')
    native_timer = None
    if objective == 'native':
        from .native_timing import NativeTimer
        native_timer = NativeTimer(compiler)
    active, equivalent = {}, {}

    def run_once(call):
        state.reset()
        call()
        state.validate(1, rtol, atol)

    def measure(index):
        call = active[index]
        state.reset()
        _notify(index, 'measurement')
        if native_timer is None:
            begin = time.perf_counter_ns()
            for _ in range(repetitions): call()
            value = (time.perf_counter_ns() - begin) / repetitions
        else: value = native_timer.measure(call, repetitions)
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError('timer returned a nonpositive or nonfinite measurement')
        state.validate(repetitions, rtol, atol)
        return value

    try:
        for i in order:
            if i not in estimates: continue
            row, config, estimate = records[i], configs[i], estimates[i]
            if expired():
                row['status'] = 'budget-skipped'
                continue
            check_context()
            row['build_attempted'] = True
            begin = time.perf_counter()
            _notify(i, 'preparation')
            try:
                with compilation_scope(compiler, max_entries=32, replay=replay):
                    executable = compiler.build_group(group, schedules=config.schedules, backend=config.backend,
                        target=target, pool=pool, workspace_limit=storage['capacity_bytes'])
            except NotImplementedError as error:
                row.update(status='unsupported', reason=str(error))
                continue
            if executable.estimate != estimate:
                raise RuntimeError('group compilation disagrees with preflight')
            binaries = _binaries(executable)
            identity = group_execution_identity(config, executable, binaries)
            row.update(binaries=binaries, dependency_plan=state.plan.to_dict(),
                       preparation_seconds=time.perf_counter()-begin)
            if identity is not None:
                row['execution_identity'] = identity
                key = _json(identity)
                if key in equivalent:
                    row.update(status='binary-equivalent', equivalent_to=equivalent[key])
                    continue
            call = executable.prepare(inputs, outputs=outputs, workspace=workspace,
                                      dependencies=state.dependencies, policy=config.policy, **entry)
            if call.dependency_plan != state.plan:
                raise RuntimeError('prepared group dependencies disagree with bound tensor accesses')
            row.update(dependency_plan=call.dependency_plan.to_dict(),
                       preparation_seconds=time.perf_counter()-begin)
            _notify(i, 'initial-check')
            run_once(call)
            for _ in range(warmups):
                _notify(i, 'warmup')
                run_once(call)
            check_context()
            row['status'] = 'prepared'
            active[i] = call
            if identity is not None:
                equivalent[key] = i
        if not active: raise RuntimeError('no group tuning candidate fits the supported configuration and budget')
        active = dict(sorted(active.items()))
        if policy is not None and policy.reference_index not in active:
            raise RuntimeError('confirmation reference could not be prepared within the budget')
        if replay is not None:
            replay.close()
        samples, orders = paired_rounds(active, rounds, measure=measure, expired=expired,
                                        check_context=check_context)
        for i, values in samples.items():
            records[i].update(status='measured', samples_ns=values, median_ns=statistics.median(values),
                              p95_ns=sorted(values)[math.ceil(len(values)*.95)-1])
        selected = min(active, key=lambda i: (records[i]['median_ns'], i))
        confirmation = None
        if policy is not None:
            confirmation = dict(candidate_index=selected, reference_index=policy.reference_index,
                                samples_ns=dict(reference=[], candidate=[]), order=[])
            if selected != policy.reference_index:
                choices = dict(reference=policy.reference_index, candidate=selected)
                for iteration in range(policy.rounds):
                    if expired(): break
                    check_context()
                    current = confirmation_order(iteration)
                    for name in current: confirmation['samples_ns'][name].append(measure(choices[name]))
                    confirmation['order'].append(current)
                    check_context()
            summary = confirmation_summary(**confirmation['samples_ns'], policy=policy)
            confirmation.update(summary=summary, status='same-as-reference' if selected == policy.reference_index
                                else 'complete' if summary['complete'] else 'budget-exhausted')
            if not summary['accepted']: selected = policy.reference_index
        _notify(selected, 'final-check')
        run_once(active[selected])
        check_context()
        report = dict(format='aks-group-tuning', version=1, timing=timing, context=context,
                      candidates=records, selected=selected, order=orders, order_scheme='adjacent-reverse-v1',
                      rounds_requested=rounds, rounds_completed=len(orders), repetitions=repetitions,
                      warmups=warmups, rtol=rtol, atol=atol, max_candidates=max_candidates,
                      max_seconds=max_seconds, elapsed_seconds=time.perf_counter()-start,
                      time_budget='soft-between-compilations-and-complete-rounds',
                      workspace_limit=workspace_limit, retained_workspace_bytes=workspace.nbytes,
                      workspace_policy=storage, state_policy=state.report, parallel_entry=parallel_entry,
                      release_accepted=False, automatic_policy_changed=False)
        if native_timer is not None: report['native_timer'] = native_timer.evidence
        if policy is not None: report.update(selection_policy=policy.to_dict(), confirmation=confirmation)
        return GroupTuningResult(active[selected], configs[selected], report)
    finally:
        state.restore()
