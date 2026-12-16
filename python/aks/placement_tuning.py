"""Measured placement selection for existing executables, without compilation."""

from dataclasses import asdict, dataclass
from contextlib import contextmanager
import json
import math
import statistics
from time import perf_counter as _clock
from time import perf_counter_ns as _clock_ns

import numpy as np

from .async_runtime import AsyncRuntime
from .memory import NumaBufferPool
from .parallel import ParallelExecutable
from .runtime import Executable, NativeExecutable, PreparedCall, file_hash
from .transfer import TransferPlacement
from .tuning import _buffers, _check_input_keys, _input_keys, _json, _poison, _validate
from .tuning_rounds import paired_order as _order
from .tuning_selection import ConfirmationPolicy, confirmation_order, confirmation_summary
from .tuning_workspace import workspace_policy


class TransferTuningError(RuntimeError):
    """Failed selection with a detached record of every attempted candidate."""

    def __init__(self, message, report):
        super().__init__(message)
        self._report = _json(report)

    @property
    def report(self): return json.loads(self._report)


class TransferTuningResult:
    """One retained plan; submit never searches or allocates tensor staging."""

    def __init__(self, plan, runtime, report, *, reused=False):
        self.plan, self.runtime = plan, runtime
        self._report = _json(report)
        self.reused = reused

    @property
    def report(self): return json.loads(self._report)

    @property
    def placement(self): return self.plan.placement

    def submit(self, *, after=()):
        return self.runtime.submit_transfer(self.plan, after=after)

    def save(self, path):
        from .placement_policy import save_transfer_report
        save_transfer_report(path, self.report)


def _executable(value):
    if type(value) is NativeExecutable: value = value.executable
    if type(value) not in (Executable, ParallelExecutable):
        raise TypeError('placement tuning requires an existing compiled executable')
    return value


@dataclass(frozen=True)
class TransferCandidate:
    """An existing schedule/backend executable and one explicit placement."""

    executable: object
    placement: TransferPlacement

    def __post_init__(self):
        executable = _executable(self.executable)
        object.__setattr__(self, 'executable', executable)
        object.__setattr__(self, 'placement', _resolve(self.placement, executable))


class JointTransferTuningResult:
    """One jointly selected executable/placement, with no search at submission."""

    def __init__(self, candidate, plan, runtime, report, *, reused=False):
        self.candidate, self.plan, self.runtime = candidate, plan, runtime
        self._report = _json(report)
        self.reused = reused

    @property
    def report(self): return json.loads(self._report)

    @property
    def placement(self): return self.candidate.placement

    @property
    def executable(self): return self.candidate.executable

    def submit(self, *, after=()):
        return self.runtime.submit_transfer(self.plan, after=after)

    def save(self, path):
        from .placement_policy import save_joint_transfer_report
        save_joint_transfer_report(path, self.report)


def transfer_candidates(executable, *, caller_workspace=False):
    """Bounded starting space, not all subsets or an HBM topology inference.

    Try direct tensors, each input alone, all inputs, outputs alone, and all
    tensors. With explicit caller scratch, try each with both scratch locations.
    Custom TransferPlacement sequences can express other subsets.
    """
    executable = _executable(executable)
    if type(caller_workspace) is not bool: raise TypeError('caller_workspace must be bool')
    names = tuple(n.attr('name') for n in executable.kernel.inputs)
    outputs = tuple(range(len(executable.kernel.outputs)))
    tensors = [((), ())]
    tensors.extend(((name,), ()) for name in names)
    tensors.extend(((names, ()), ((), outputs), (names, outputs)))
    spaces = ('caller', 'pool') if caller_workspace else ('pool',)
    return tuple(dict.fromkeys(TransferPlacement(i, o, w) for i, o in tensors for w in spaces))


def _resolve(placement, executable):
    if type(placement) is not TransferPlacement: raise TypeError('expected TransferPlacement')
    names = tuple(n.attr('name') for n in executable.kernel.inputs)
    indices = tuple(range(len(executable.kernel.outputs)))
    inputs = names if placement.inputs is None else placement.inputs
    outputs = indices if placement.outputs is None else placement.outputs
    if not set(inputs) <= set(names) or not set(outputs) <= set(indices):
        raise ValueError('placement names or indices do not belong to the kernel')
    return TransferPlacement(tuple(n for n in names if n in inputs),
                             tuple(i for i in indices if i in outputs), placement.workspace)


def _prepare_search(executable, inputs, *, runtime, memory_pool, outputs, reference,
                  rtol, atol, environment, placements=None, workspace=None,
                  rounds=8, repetitions=4, warmups=1, max_candidates=32,
                  pool_limit=None, max_seconds=300, policy=None, key_inputs=(), state=None):
    """Validate both fresh searches and cache requests before buffer mutation."""
    executable = _executable(executable)
    if not isinstance(runtime, AsyncRuntime) or not isinstance(memory_pool, NumaBufferPool):
        raise TypeError('placement tuning requires AsyncRuntime and NumaBufferPool')
    for name, value, minimum in (('rounds', rounds, 2), ('repetitions', repetitions, 1),
                                 ('warmups', warmups, 0), ('max_candidates', max_candidates, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    for name, value in (('rtol', rtol), ('atol', atol), ('max_seconds', max_seconds)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if max_seconds == 0: raise ValueError('max_seconds must be positive')
    if not isinstance(environment, dict) or not environment:
        raise ValueError('record a nonempty environment including original buffer placement')
    environment = json.loads(_json(environment))
    from .tuning_state import buffers, references
    kernel, inputs, outputs, refs = (_buffers(executable.kernel, inputs, outputs, reference)
                                    if state is None else buffers(state))
    all_refs = refs if state is None else references(state)
    _input_keys(inputs, key_inputs)
    if kernel.digest != executable.kernel.digest: raise ValueError('specialization mismatch')
    if any(not a.flags.c_contiguous for a in (*inputs.values(), *outputs)):
        raise ValueError('transfer tuning requires C-contiguous inputs and outputs')
    if workspace is not None:
        if type(workspace) is not np.ndarray: raise TypeError('workspace must be a plain NumPy array')
        workspace_policy(workspace, inputs, (*outputs, *all_refs), workspace.nbytes)
        if workspace.nbytes < executable.workspace_bytes:
            raise ValueError('caller workspace is too small')
    configs = tuple(_resolve(p, executable) for p in (
        transfer_candidates(executable, caller_workspace=workspace is not None)
        if placements is None else placements))
    if not configs or len(set(configs)) != len(configs):
        raise ValueError('nonempty, semantically distinct placement sequence required')
    if workspace is None and any(p.workspace == 'caller' for p in configs):
        raise ValueError('caller placement requires explicit workspace')
    if policy is not None:
        if not isinstance(policy, ConfirmationPolicy): raise TypeError('expected ConfirmationPolicy')
        policy.validate_space(len(configs), max_candidates)
    allocator = memory_pool.allocator
    limit = allocator.budget_bytes if pool_limit is None else pool_limit
    if type(limit) is not int or not 0 <= limit <= allocator.budget_bytes:
        raise ValueError('pool_limit must be within the allocator budget')
    runtime.synchronize(0)
    if memory_pool.stats['closed']: raise RuntimeError('buffer pool is closed')
    return executable, inputs, outputs, refs, configs, limit, environment


@contextmanager
def _transfer_state(executable, inputs, outputs, reference, runtime, input_reference, snapshot_limit, key_inputs):
    from .tuning_state import mutable_state
    if not isinstance(runtime, AsyncRuntime): raise TypeError('expected AsyncRuntime')
    # Never snapshot or restore buffers while a previous transfer is in flight.
    runtime.synchronize(0)
    state = mutable_state(_executable(executable).kernel, inputs, outputs, reference,
        repetitions=1, input_reference=input_reference, snapshot_limit=snapshot_limit, key_inputs=key_inputs)
    try:
        yield state
    finally:
        if state is not None: state.restore()


def tune_transfer(executable, inputs, *, runtime, memory_pool, outputs, reference,
                  rtol, atol, environment, placements=None, workspace=None,
                  rounds=8, repetitions=4, warmups=1, max_candidates=32,
                  pool_limit=None, max_seconds=300, policy=None, key_inputs=(),
                  input_reference=None, snapshot_limit=1 << 30):
    """Choose placement by complete asynchronous replay latency on fixed buffers.

    Callers must provide exclusive access to tensors, allocator/pool and runtime.
    One candidate is allocated at a time, including during confirmation. Buffer
    allocation/preparation, poisoning and checks are outside timing; submission,
    input copies, compute, writeback and completion wait are inside. Every new
    plan is checked and warmed before timing. The soft search deadline never
    interrupts an in-flight kernel. Reports are evidence, not executable caches.

    Each repetition is one independent full replay, not a consecutive native
    batch. Mutable references therefore use count 1 only. State resets and
    validation are outside timing; all required input writebacks are inside.
    """
    with _transfer_state(executable, inputs, outputs, reference, runtime,
                         input_reference, snapshot_limit, key_inputs) as state:
        return _tune_transfer(executable, inputs, runtime=runtime, memory_pool=memory_pool,
            outputs=outputs, reference=reference, rtol=rtol, atol=atol, environment=environment,
            placements=placements, workspace=workspace, rounds=rounds, repetitions=repetitions,
            warmups=warmups, max_candidates=max_candidates, pool_limit=pool_limit,
            max_seconds=max_seconds, policy=policy, key_inputs=key_inputs, state=state)


def _tune_transfer(executable, inputs, *, runtime, memory_pool, outputs, reference,
                   rtol, atol, environment, placements, workspace, rounds, repetitions,
                   warmups, max_candidates, pool_limit, max_seconds, policy, key_inputs, state):
    executable, inputs, outputs, refs, configs, limit, environment = _prepare_search(
        executable, inputs, runtime=runtime, memory_pool=memory_pool, outputs=outputs,
        reference=reference, rtol=rtol, atol=atol, environment=environment,
        placements=placements, workspace=workspace, rounds=rounds, repetitions=repetitions,
        warmups=warmups, max_candidates=max_candidates, pool_limit=pool_limit,
        max_seconds=max_seconds, policy=policy, key_inputs=key_inputs, state=state)
    return _search_transfers(tuple(TransferCandidate(executable, p) for p in configs),
        inputs, outputs, refs, runtime=runtime, memory_pool=memory_pool,
        workspace=workspace, rtol=rtol, atol=atol, environment=environment,
        limit=limit, rounds=rounds, repetitions=repetitions, warmups=warmups,
        max_candidates=max_candidates, max_seconds=max_seconds, policy=policy,
        key_inputs=key_inputs, joint=False, state=state)


def tune_transfer_candidates(candidates, inputs, *, runtime, memory_pool, outputs, reference,
                             rtol, atol, environment, workspace=None, rounds=8,
                             repetitions=4, warmups=1, max_candidates=32,
                             pool_limit=None, max_seconds=300, policy=None, key_inputs=(),
                             input_reference=None, snapshot_limit=1 << 30):
    """Jointly measure existing schedules and placements in one balanced search.

    All executables must implement the identical specialized kernel. Candidates
    may vary backend, schedule, parallel plan and scratch size. One shared
    runtime, staging pool, caller buffers and accuracy contract apply to all.
    Compilation is outside this API. Every measured replay includes required
    transfers, repacking, execution, synchronization and output writeback.
    """
    candidates = tuple(candidates)
    if not candidates or any(type(c) is not TransferCandidate for c in candidates):
        raise TypeError('a nonempty sequence of TransferCandidate is required')
    if len({c.executable.kernel.digest for c in candidates}) != 1:
        raise ValueError('joint candidates must implement the same specialized kernel')
    with _transfer_state(candidates[0].executable, inputs, outputs, reference, runtime,
                         input_reference, snapshot_limit, key_inputs) as state:
        return _tune_transfer_candidates(candidates, inputs, runtime=runtime, memory_pool=memory_pool,
            outputs=outputs, reference=reference, rtol=rtol, atol=atol, environment=environment,
            workspace=workspace, rounds=rounds, repetitions=repetitions, warmups=warmups,
            max_candidates=max_candidates, pool_limit=pool_limit, max_seconds=max_seconds,
            policy=policy, key_inputs=key_inputs, state=state)


def _tune_transfer_candidates(candidates, inputs, *, runtime, memory_pool, outputs, reference,
                             rtol, atol, environment, workspace, rounds, repetitions, warmups,
                             max_candidates, pool_limit, max_seconds, policy, key_inputs, state):
    inputs, reference = dict(inputs), tuple(reference)
    outputs = None if outputs is None else tuple(outputs)
    key_inputs = tuple(key_inputs)
    # Complete validation for every choice before allocating staging or touching
    # outputs. The candidate budget truncates measurements, not safety checks.
    for candidate in candidates:
        _, checked_inputs, checked_outputs, refs, _, limit, environment = _prepare_search(
            candidate.executable, inputs, runtime=runtime, memory_pool=memory_pool,
            outputs=outputs, reference=reference, rtol=rtol, atol=atol,
            environment=environment, placements=(candidate.placement,), workspace=workspace,
            rounds=rounds, repetitions=repetitions, warmups=warmups,
            max_candidates=max_candidates, pool_limit=pool_limit,
            max_seconds=max_seconds, key_inputs=key_inputs, state=state)
        inputs, outputs, reference = checked_inputs, checked_outputs, refs
        if type(candidate.executable) is ParallelExecutable:
            runtime._check_pool(candidate.executable.pool)
    if policy is not None:
        if not isinstance(policy, ConfirmationPolicy): raise TypeError('expected ConfirmationPolicy')
        policy.validate_space(len(candidates), max_candidates)
    return _search_transfers(candidates, checked_inputs, checked_outputs, refs,
        runtime=runtime, memory_pool=memory_pool, workspace=workspace,
        rtol=rtol, atol=atol, environment=environment, limit=limit, rounds=rounds,
        repetitions=repetitions, warmups=warmups, max_candidates=max_candidates,
        max_seconds=max_seconds, policy=policy, key_inputs=key_inputs, joint=True, state=state)


def _search_transfers(candidates, inputs, outputs, refs, *, runtime, memory_pool,
                      workspace, rtol, atol, environment, limit, rounds, repetitions,
                      warmups, max_candidates, max_seconds, policy, key_inputs, joint, state=None):
    executable = candidates[0].executable
    kernel, allocator = executable.kernel, memory_pool.allocator
    modified = () if state is None else state.modified_names[0]
    page = allocator._page_size
    def rounded(size): return ((size + page - 1) // page) * page
    def footprint(candidate):
        p = candidate.placement
        return (sum(rounded(inputs[n].nbytes) for n in p.inputs)
                + sum(rounded(outputs[i].nbytes) for i in p.outputs)
                + (rounded(candidate.executable.workspace_bytes) if p.workspace == 'pool' else 0))
    records = [dict(index=i, placement=asdict(c.placement), pool_bytes=footprint(c),
                    copy_bytes=sum(inputs[n].nbytes for n in c.placement.inputs)
                               + sum(inputs[n].nbytes for n in c.placement.inputs if n in modified)
                               + sum(outputs[j].nbytes for j in c.placement.outputs),
                    operation_count=1 + len(c.placement.inputs) + len(c.placement.outputs)
                                    + sum(n in modified for n in c.placement.inputs),
                    samples_ns=[], visits=[], status='pending')
               for i, c in enumerate(candidates)]
    children = tuple(dict.fromkeys(executable.artifact_children)) if type(executable) is ParallelExecutable else (executable,)
    def descriptor(a): return dict(shape=list(a.shape), strides=list(a.strides), dtype=a.dtype.str)
    from .placement_policy import placement_context
    context = placement_context(executable, inputs, outputs, runtime, memory_pool, workspace,
                                environment, rtol, atol, limit, key_inputs, state=state)
    contexts = {id(executable): context}
    executables = {id(executable): executable}
    for candidate in candidates:
        exe = candidate.executable
        if id(exe) not in contexts:
            contexts[id(exe)] = placement_context(exe, inputs, outputs, runtime, memory_pool,
                workspace, environment, rtol, atol, limit, key_inputs, state=state)
            executables[id(exe)] = exe
    identities = [(_json(contexts[id(c.executable)]), c.placement) for c in candidates]
    if len(set(identities)) != len(identities):
        raise ValueError('duplicate executable and placement contracts')
    report = dict(schema='aks-transfer-tuning-v2', timing='async-submit-to-completion-host-wall-ns',
        context=context,
        preparation='sequential-reprepare-and-warm', environment=environment,
        kernel=kernel.to_dict(include_sources=False),
        binaries=[dict(path=str(c.library), sha256=file_hash(c.library), metadata=c.metadata) for c in children],
        inputs={n: descriptor(a) for n, a in inputs.items()}, outputs=[descriptor(a) for a in outputs],
        workspace=descriptor(workspace) if workspace is not None else None,
        workers=runtime.workers,
        compute_pool_cpus=list(executable.pool.cpus) if type(executable) is ParallelExecutable else [],
        memory_node=allocator.node, memory_kind='caller-described', page_bytes=page,
        pool_limit=limit, allocator_budget=allocator.budget_bytes, initial_pool=memory_pool.stats,
        queue_capacity=runtime._capacity,
        rounds=rounds, repetitions=repetitions, warmups=warmups, max_candidates=max_candidates,
        max_seconds=max_seconds, rtol=rtol, atol=atol, candidates=records, selected_index=None)
    if state is not None: report['state_policy'] = state.report
    if joint:
        report['schema'] = 'aks-joint-transfer-tuning-v1'
        report['contexts'] = list(contexts.values())
        for key in ('context', 'binaries', 'compute_pool_cpus'): del report[key]
        indices = {identity: i for i, identity in enumerate(contexts)}
        for row, candidate in zip(records, candidates):
            row['executable_index'] = indices[id(candidate.executable)]
    start = _clock()
    from .tuning_state import references
    all_refs = refs if state is None else references(state)
    arrays = (*inputs.values(), *outputs, *all_refs, *((workspace,) if workspace is not None else ()))
    signatures = tuple(PreparedCall._signature(a) for a in arrays)

    def check_buffers():
        if tuple(PreparedCall._signature(a) for a in arrays) != signatures:
            raise ValueError('tuning buffer metadata changed')
        _check_input_keys(context, inputs, key_inputs)

    def expired(): return _clock() - start >= max_seconds

    def fail(message):
        report['elapsed_seconds'] = _clock() - start
        raise TransferTuningError(message, report)

    def prepare(index):
        check_buffers()
        # Cached pages may be evicted; live pages and external allocator leases
        # cannot. Each plan must fit independently, not cumulatively with rivals.
        available = allocator.budget_bytes - allocator.used_bytes + memory_pool.stats['cached_bytes']
        if records[index]['pool_bytes'] > min(limit, available):
            raise MemoryError('placement exceeds page-rounded pool headroom')
        candidate = candidates[index]
        p = candidate.placement
        return candidate.executable.prepare_transfer(memory_pool, outputs=outputs, placement=p,
            workspace=workspace if p.workspace == 'caller' else None, **inputs)

    def replay(plan, timed=False):
        check_buffers()
        if state is None: _poison(outputs, refs)
        else: state.reset()
        _poison(plan._call.outputs, refs)
        begin = _clock_ns() if timed else None
        run = runtime.submit_transfer(plan)
        try:
            run.wait()
        except BaseException:
            run.cancel()
            run.wait()
            raise
        elapsed = _clock_ns() - begin if timed else None
        if state is None: _validate(outputs, refs, rtol, atol)
        else: state.validate(1, rtol, atol)
        if timed and (elapsed <= 0 or not math.isfinite(elapsed)):
            raise RuntimeError('timer returned a nonpositive or nonfinite measurement')
        return elapsed

    def visit(index, timed, phase):
        record = dict(phase=phase, samples_ns=[], status='preparing')
        records[index]['visits'].append(record)
        plan = prepare(index)
        try:
            record['status'] = 'validating'
            replay(plan)
            if timed:
                for _ in range(warmups): replay(plan)
                record['status'] = 'measuring'
                for _ in range(repetitions): record['samples_ns'].append(replay(plan, True))
                record['status'] = 'passed'
                return statistics.mean(record['samples_ns'])
            record['status'] = 'passed'
        finally:
            # No candidate plan escapes this visit; completed events retain no
            # tensors. The pool can reuse or evict its pages for the next visit.
            del plan

    def attempt(index, timed, phase):
        try:
            return visit(index, timed, phase)
        except MemoryError as error:
            records[index].update(status='memory-skipped', reason=str(error))
        except AssertionError as error:
            records[index].update(status='incorrect', reason=str(error))
        except Exception as error:
            records[index].update(status='failed', reason=f'{type(error).__name__}: {error}')
            fail(f'placement {index} failed; no plan selected')
        return None

    active = []
    for index, row in enumerate(records):
        if index >= max_candidates or expired():
            row['status'] = 'budget-skipped'
            continue
        if row['operation_count'] > runtime._capacity:
            row.update(status='capacity-skipped', reason='plan exceeds asynchronous queue capacity')
            continue
        attempt(index, False, 'admission')
        if row['status'] == 'pending':
            row['status'] = 'ready'
            active.append(index)
    for turn in range(rounds):
        if expired() or not active: break
        for position in _order(len(active), turn):
            if expired(): break
            index = active[position]
            value = attempt(index, True, 'search')
            if value is not None: records[index]['samples_ns'].append(value)
        active = [i for i in active if records[i]['status'] == 'ready']
    common = min((len(records[i]['samples_ns']) for i in active), default=0)
    report['common_rounds'] = common
    report['ranked_indices'] = list(active)
    if common < 2: fail('fewer than two common timing rounds; no plan selected')
    for index in active:
        row = records[index]
        row.update(status='measured', median_ns=statistics.median(row['samples_ns'][:common]),
                   p95_ns=float(np.percentile(row['samples_ns'][:common], 95)))
    proposed = min(active, key=lambda i: (records[i]['median_ns'], i))
    selected = proposed
    report['proposed_index'] = proposed
    if policy is not None:
        baseline = policy.reference_index
        if baseline not in active: fail('confirmation reference did not pass search')
        confirmation = dict(policy=policy.to_dict(), reference_ns=[], candidate_ns=[], visits=[])
        report['confirmation'] = confirmation
        if proposed != baseline:
            complete = True
            for turn in range(policy.rounds):
                if expired(): break
                pair = {}
                for role in confirmation_order(turn):
                    index = baseline if role == 'reference' else proposed
                    pair[role] = attempt(index, True, 'confirmation')
                    confirmation['visits'].append(dict(round=turn, role=role, index=index, ns=pair[role]))
                    if pair[role] is None:
                        complete = False
                        break
                if not complete: break
                confirmation['reference_ns'].append(pair['reference'])
                confirmation['candidate_ns'].append(pair['candidate'])
            summary = confirmation_summary(confirmation['reference_ns'], confirmation['candidate_ns'], policy)
            confirmation['summary'] = summary
            selected = proposed if complete and summary['accepted'] else baseline
        else:
            confirmation['reason'] = 'reference-is-search-winner'
    if records[selected]['status'] != 'measured': fail('selected placement no longer valid')
    try:
        plan = prepare(selected)
        replay(plan)
        for identity, exe in executables.items():
            if placement_context(exe, inputs, outputs, runtime, memory_pool, workspace,
                                 environment, rtol, atol, limit, key_inputs, state=state) != contexts[identity]:
                raise ValueError('placement context changed during tuning')
    except Exception as error:
        records[selected].update(status='failed-finalization', reason=f'{type(error).__name__}: {error}')
        fail('selected placement could not be prepared and validated')
    report.update(selected_index=selected, elapsed_seconds=_clock() - start,
                  retained_pool_bytes=records[selected]['pool_bytes'], final_pool=memory_pool.stats)
    if joint: return JointTransferTuningResult(candidates[selected], plan, runtime, report)
    return TransferTuningResult(plan, runtime, report)
