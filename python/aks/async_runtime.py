"""Bounded two-lane execution with buffer hazards and explicit CPU ownership."""

from collections import deque
from dataclasses import dataclass, replace
import ctypes
import os
import platform
import threading
import time

import numpy as np

from .runtime import PreparedCall
from .pool import PreparedBatch, PreparedSequence, PreparedStages
from .parallel import PreparedLaunch
from .bfloat16 import is_numeric_storage


_TERMINAL_STATES = ('succeeded', 'failed', 'cancelled')


class AsyncExecutionError(RuntimeError):
    pass


@dataclass(frozen=True)
class _Request:
    lane: str
    reads: tuple
    writes: tuple
    after: tuple = ()
    call: object = None
    byte_count: int = 0
    caller_cpu: object = None
    parents: tuple = ()
    guards: tuple = ()
    validation: object = None


class TransferRun:
    """A submission's events and labels, without ownership of tensor buffers."""

    def __init__(self, entries, pipelined):
        self._entries = tuple(entries)
        self._pipelined = pipelined

    @property
    def events(self): return tuple(event for _, _, event in self._entries)

    @property
    def pipelined(self): return self._pipelined

    @property
    def done(self): return all(event.done for event in self.events)

    @property
    def records(self):
        return [dict(event.record, group=group, role=role) for group, role, event in self._entries]

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        failure = None
        for event in self.events:
            remaining = None if deadline is None else max(0, deadline - time.monotonic())
            try:
                event.wait(remaining)
            except AsyncExecutionError as error:
                failure = failure or str(error)
        # Drain every operation before reporting failure, including a running
        # compute whose writeback may already have been cancelled.
        if failure is not None: raise AsyncExecutionError(failure)

    def cancel(self):
        return sum(event.cancel() for event in self.events)


class CompletionEvent:
    """Completion/timing metadata only; completed events do not retain buffers."""

    def __init__(self, condition, owner, index, lane, dependencies, byte_count):
        self._condition, self._owner = condition, owner
        self._pid = os.getpid()
        self._index, self._lane = index, lane
        self._dependencies = tuple(event._index for event in dependencies)
        self._bytes = byte_count
        self._state, self._error, self._cancel_requested = 'queued', None, False
        self._submitted = time.perf_counter_ns()
        self._started = self._finished = None

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError('completion events cannot be used after fork')

    @property
    def done(self):
        self._check_process()
        with self._condition:
            return self._state in _TERMINAL_STATES

    def cancel(self):
        self._check_process()
        with self._condition:
            if self._state != 'queued': return False
            self._cancel_requested = True
            self._condition.notify_all()
            return True

    def wait(self, timeout=None):
        self._check_process()
        with self._condition:
            if not self._condition.wait_for(lambda: self._state in _TERMINAL_STATES, timeout):
                raise TimeoutError('asynchronous operation did not complete before timeout')
            if self._state != 'succeeded':
                raise AsyncExecutionError(self._error or 'operation cancelled')

    @property
    def record(self):
        self._check_process()
        with self._condition:
            return dict(index=self._index, lane=self._lane, state=self._state,
                        dependencies=list(self._dependencies), bytes=self._bytes,
                        submitted_ns=self._submitted, started_ns=self._started,
                        finished_ns=self._finished, error=self._error)


class _Operation:
    def __init__(self, event, reads, writes, dependencies, call=None, caller_cpu=None, guards=(), validation=None):
        self.event, self.reads, self.writes = event, tuple(reads), tuple(writes)
        self.dependencies, self.call = tuple(dependencies), call
        self.caller_cpu = caller_cpu
        self.guards = tuple(guards)
        self._validation = validation
        self.buffers = (() if validation is not None else
                        tuple({id(a): a for a in (*reads, *writes)}.values()))
        self.signatures = tuple(PreparedCall._signature(a) for a in self.buffers)

    def validate(self):
        if self._validation is not None:
            self._validation()
            return
        if any(PreparedCall._signature(a) != signature for a, signature in self.guards):
            raise ValueError('asynchronous source buffer metadata changed after submission')
        if tuple(PreparedCall._signature(a) for a in self.buffers) != self.signatures:
            raise ValueError('asynchronous buffer metadata changed after submission')

    def execute(self):
        self.validate()
        if self.call is None:
            source, destination = self.reads[0], self.writes[0]
            if source.nbytes:
                ctypes.memmove(destination.ctypes.data, source.ctypes.data, source.nbytes)
        else:
            if self.caller_cpu is None:
                self.call()
            else:
                saved = os.sched_getaffinity(0)
                try:
                    os.sched_setaffinity(0, [self.caller_cpu])
                    if os.sched_getaffinity(0) != {self.caller_cpu}:
                        raise RuntimeError('pool caller CPU placement failed')
                    self.call()
                finally:
                    os.sched_setaffinity(0, saved)
                    if os.sched_getaffinity(0) != saved:
                        raise RuntimeError('async service CPU restoration failed')

    def release(self):
        self.reads = self.writes = self.buffers = self.signatures = self.dependencies = ()
        self.call = None
        self.guards = ()
        self._validation = None


class AsyncRuntime:
    """One pinned copy lane and one pinned compute/coordinator lane.

    Conflicting in-flight buffer accesses create dependencies automatically.
    External mutation or external execution using these buffers is forbidden
    until completion. Failures/cancellation poison this runtime; recreate it
    after inspecting results. Capacity includes running and queued operations.
    This is not a DMA backend or an automatic memory placement policy.
    """

    def __init__(self, *, copy_cpu, compute_cpu, max_pending=16):
        if platform.system() != 'Linux':
            raise NotImplementedError('asynchronous runtime currently requires Linux affinity')
        allowed = os.sched_getaffinity(0)
        cpus = (copy_cpu, compute_cpu)
        if any(type(cpu) is not int or cpu not in allowed for cpu in cpus) or copy_cpu == compute_cpu:
            raise ValueError('copy and compute CPUs must be distinct and within caller affinity')
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError('max_pending must be a positive integer')
        self._pid = os.getpid()
        self._token = object()
        self._condition = threading.Condition()
        self._cpus = dict(copy=copy_cpu, compute=compute_cpu)
        self._allowed = frozenset(allowed)
        self._capacity = max_pending
        self._queues = dict(copy=deque(), compute=deque())
        self._pending = {}
        self._index = 0
        self._closed = False
        self._failure = None
        self._ready = {}
        self._threads = []
        try:
            for lane in self._queues:
                thread = threading.Thread(target=self._worker, args=(lane,), name='aks-' + lane)
                thread.start()
                self._threads.append(thread)
            with self._condition:
                self._condition.wait_for(lambda: len(self._ready) == 2)
                if self._failure: raise AsyncExecutionError(self._failure)
        except BaseException:
            self.close()
            raise

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError('create a new asynchronous runtime after fork')

    @property
    def workers(self):
        self._check_process()
        with self._condition:
            return {lane: dict(info) for lane, info in self._ready.items()}

    @staticmethod
    def _conflict(first, reads, writes):
        return (any(np.shares_memory(a, b) for a in first.writes for b in (*reads, *writes)) or
                any(np.shares_memory(a, b) for a in first.reads for b in writes))

    def _submit(self, lane, reads, writes, after, call=None, byte_count=0, caller_cpu=None):
        request = _Request(lane, tuple(reads), tuple(writes), tuple(after), call, byte_count, caller_cpu)
        return self._submit_requests((request,))[0]

    def _submit_requests(self, requests, prepare_result=None, *, intra_dependencies=None, after=()):
        self._check_process()
        requests = tuple(requests)
        after = tuple(after)
        if not requests: raise ValueError('submission requires at least one operation')
        if intra_dependencies is not None and len(intra_dependencies) != len(requests):
            raise ValueError('prepared dependency coverage differs from requests')
        if any(type(event) is not CompletionEvent or event._owner is not self._token for event in after):
            raise ValueError('dependencies must be events from this runtime')
        for request in requests:
            if any(type(event) is not CompletionEvent or event._owner is not self._token for event in request.after):
                raise ValueError('dependencies must be events from this runtime')
        with self._condition:
            if self._closed: raise RuntimeError('asynchronous runtime is closed')
            if self._failure: raise AsyncExecutionError(self._failure)
            if len(self._pending) + len(requests) > self._capacity:
                raise RuntimeError('asynchronous queue capacity exhausted; wait for completion')
            for operation in self._pending.values():
                operation.validate()
            pending = self._pending.copy()
            queues = {lane: deque(queue) for lane, queue in self._queues.items()}
            lane_tail = {op.event._lane: op.event for op in pending.values()}
            events = []
            for request_index, request in enumerate(requests):
                dependencies = dict.fromkeys((*after, *request.after))
                parents = request.parents if intra_dependencies is None else (*request.parents, *intra_dependencies[request_index])
                for index in parents:
                    if type(index) is not int or not 0 <= index < len(events):
                        raise ValueError('operation dependencies must refer to earlier requests')
                    dependencies[events[index]] = None
                # Static graph hazards were checked at preparation. External
                # pending operations still require live conflict detection.
                conflicts = pending if intra_dependencies is None else self._pending
                for operation in conflicts.values():
                    if self._conflict(operation, request.reads, request.writes):
                        dependencies[operation.event] = None
                previous_lane = lane_tail.get(request.lane)
                if previous_lane is not None: dependencies[previous_lane] = None
                # Every dependency belongs to this runtime and its condition is
                # held, so public event locking/process checks are redundant here.
                if any(event._state in ('failed', 'cancelled') for event in dependencies):
                    raise AsyncExecutionError('cannot depend on a failed or cancelled operation')
                event = CompletionEvent(self._condition, self._token, self._index + len(events),
                                        request.lane, dependencies, request.byte_count)
                operation = _Operation(event, request.reads, request.writes, dependencies,
                                       request.call, request.caller_cpu, request.guards, request.validation)
                pending[event._index] = operation
                lane_tail[request.lane] = event
                queues[request.lane].append(operation)
                events.append(event)
            # Publish only after every descriptor, dependency and queue has
            # been constructed. Workers cannot observe a partial submission.
            result, next_index = tuple(events), self._index + len(events)
            if prepare_result is not None: result = prepare_result(result)
            self._pending, self._queues, self._index = pending, queues, next_index
            self._condition.notify_all()
            return result

    def copy(self, source, destination, *, after=()):
        return self._submit_requests((self._copy_request(source, destination, after),))[0]

    @staticmethod
    def _copy_request(source, destination, after=(), *, parents=(), validation=None):
        for array in (source, destination):
            if (type(array) is not np.ndarray or not is_numeric_storage(array.dtype) or
                    not array.flags.c_contiguous):
                raise TypeError('async copy requires plain numeric C-contiguous NumPy arrays')
        if source.shape != destination.shape or source.dtype != destination.dtype:
            raise ValueError('async copy requires matching shape and dtype; no conversion or broadcasting')
        if not destination.flags.writeable:
            raise ValueError('async copy destination must be writable')
        if np.shares_memory(source, destination):
            raise ValueError('async copy buffers must not overlap')
        return _Request('copy', (source,), (destination,), tuple(after), byte_count=source.nbytes,
                        parents=parents, validation=validation)

    def submit(self, prepared, *, after=()):
        return self._submit_requests((self._compute_request(prepared, after),))[0]

    def _compute_request(self, prepared, after=()):
        request, pool = self._describe_compute(prepared, after)
        if pool is not None: self._check_pool(pool)
        return request

    def _check_pool(self, pool):
        cpus = set(pool.cpus)
        if not cpus <= self._allowed:
            raise ValueError('native pool CPUs exceed the async runtime caller CPU budget')
        if cpus & set(self._cpus.values()):
            raise ValueError('native pool worker CPUs must not overlap async service CPUs')

    @staticmethod
    def _describe_compute(prepared, after=(), *, parents=(), validation=None):
        from .source_grid import PreparedGrid
        from .jit import PreparedFunction
        from .function_bundle import _LoadedCall
        if type(prepared) in (PreparedFunction, PreparedGrid, _LoadedCall):
            from .grid_async import describe_grid
            return describe_grid(prepared, after, parents=parents, validation=validation)
        caller_cpu = None
        pool = None
        if type(prepared) is PreparedCall:
            calls = (prepared,)
        elif type(prepared) is PreparedLaunch:
            # Parent buffers cover every private task view and scratch slice.
            # Execute the managed entry itself, preserving its native guards.
            calls = (prepared,)
            pool = prepared._batch.pool
            if prepared._policy == 'caller': caller_cpu = pool.cpus[0]
        elif type(prepared) in (PreparedBatch, PreparedSequence, PreparedStages):
            pool = prepared.pool
            if (type(prepared) is PreparedSequence or
                    type(prepared) is PreparedStages and 'caller' in prepared.policies):
                caller_cpu = prepared.pool.cpus[0]
            calls = prepared.calls
        else:
            raise TypeError('submit requires a prepared kernel call, managed launch, batch, sequence or stages')
        reads = tuple(a for call in calls for a in getattr(call, 'reads', call.inputs))
        writes = tuple(a for call in calls for a in (*getattr(call, 'writes', call.outputs), call.workspace))
        return (_Request('compute', reads, writes, tuple(after), call=prepared, caller_cpu=caller_cpu,
                         parents=parents, validation=validation), pool)

    def submit_transfer(self, plan, *, after=()):
        return self.submit_transfers((plan,), after=after)

    def submit_transfer_graph(self, graph, *, after=()):
        from .transfer_graph import PreparedTransferGraph
        self._check_process()
        if type(graph) is not PreparedTransferGraph:
            raise TypeError('submit_transfer_graph requires a PreparedTransferGraph')
        if not len(graph._requests) == len(graph._operation_checks) == len(graph._steps):
            raise ValueError('prepared metadata check coverage differs from graph steps')
        graph._validate()
        if not graph._lock.acquire(False):
            raise RuntimeError('transfer graph submission is already in progress')
        try:
            if any(not event.done for event in graph._events):
                raise RuntimeError('transfer graph is still in flight')
            for pool, cpus in graph._request_pools:
                self._check_pool(pool)
                if tuple(pool.cpus) != cpus:
                    raise ValueError('native pool CPU configuration changed; prepare a new transfer graph')
            def prepare_result(events):
                run = TransferRun(((s.group, s.role, event) for s, event in zip(graph._steps, events)),
                                  pipelined=len(graph.original_calls) > 1)
                graph._events = events
                return run
            return self._submit_requests(graph._requests, prepare_result,
                                         intra_dependencies=graph._hazards, after=after)
        finally:
            graph._lock.release()

    def submit_transfers(self, plans, *, after=(), pipeline=False):
        from .transfer import PreparedTransfer
        self._check_process()
        plans, after = tuple(plans), tuple(after)
        if not plans or any(type(plan) is not PreparedTransfer for plan in plans):
            raise TypeError('submit_transfers requires prepared transfer plans')
        if len({id(plan) for plan in plans}) != len(plans):
            raise ValueError('one transfer plan cannot appear twice in a submission')
        if type(pipeline) is not bool: raise TypeError('pipeline must be bool')
        acquired = []
        try:
            for plan in sorted(plans, key=id):
                plan._check_process()
                if not plan._lock.acquire(False): raise RuntimeError('transfer plan submission is already in progress')
                acquired.append(plan)
                if any(not event.done for event in plan._events):
                    raise RuntimeError('transfer plan is still in flight')
                plan._validate()
            # Prefetching a later group's source before an earlier writeback
            # would violate program order. Preserve order for shared outputs.
            independent = all(not (
                any(np.shares_memory(a, b) for a in left.writes for b in (*right.reads, *right.writes)) or
                any(np.shares_memory(a, b) for a in left.reads for b in right.writes))
                for i, left in enumerate(plans) for right in plans[i + 1:])
            pipelined = pipeline and independent and len(plans) > 1
            requests, labels, compute_indices = [], [], {}
            def append(request, group, role, parents=()):
                index = len(requests)
                requests.append(replace(request, parents=tuple(parents)))
                labels.append((group, role))
                return index
            def writeback(group):
                plan = plans[group]
                copied = tuple(append(self._copy_request(plan._call.outputs[i], plan.outputs[i], after), group, f'output:{i}',
                                    (compute_indices[group],))
                             for i in plan._output_copies)
                copied += tuple(append(self._copy_request(plan._call.inputs[i], plan.inputs[i], after),
                                       group, f'writeback:{i}', (compute_indices[group],))
                                for i in plan._input_writebacks)
                # With direct outputs, compute itself is the group's completion.
                return copied or (compute_indices[group],)
            previous_outputs = ()
            for group, plan in enumerate(plans):
                parents = () if pipelined else previous_outputs
                copied = tuple(append(self._copy_request(plan.inputs[i], plan._call.inputs[i], after), group, f'input:{i}', parents)
                               for i in plan._input_copies)
                if pipelined and group: writeback(group - 1)
                compute_indices[group] = append(self._compute_request(plan._call, after), group, 'compute',
                                                (*copied, *parents))
                if not pipelined: previous_outputs = writeback(group)
            if pipelined: writeback(len(plans) - 1)
            def prepare_result(events):
                grouped = tuple(tuple(event for (owner, _), event in zip(labels, events) if owner == group)
                                for group in range(len(plans)))
                run = TransferRun(((group, role, event) for (group, role), event in zip(labels, events)), pipelined)
                for plan, owned in zip(plans, grouped): plan._events = owned
                return run
            return self._submit_requests(requests, prepare_result)
        finally:
            for plan in reversed(acquired): plan._lock.release()

    def _worker(self, lane):
        try:
            os.sched_setaffinity(0, [self._cpus[lane]])
            actual = tuple(sorted(os.sched_getaffinity(0)))
            if actual != (self._cpus[lane],): raise RuntimeError('worker affinity verification failed')
            info = dict(cpu=self._cpus[lane], tid=threading.get_native_id())
        except BaseException as error:
            with self._condition:
                self._failure = f'{type(error).__name__}: {error}'
                self._ready[lane] = dict(error=self._failure)
                self._condition.notify_all()
            return
        with self._condition:
            self._ready[lane] = info
            self._condition.notify_all()
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._queues[lane] or self._closed)
                if not self._queues[lane]: return
                operation = self._queues[lane][0]
                event = operation.event
                self._condition.wait_for(lambda: self._failure or event._cancel_requested or
                                         all(dependency._state in _TERMINAL_STATES for dependency in operation.dependencies))
                self._queues[lane].popleft()
                cancelled = bool(self._failure or event._cancel_requested)
                if cancelled:
                    state = 'cancelled'
                    error_text = self._failure or 'operation cancelled before execution'
                else:
                    event._state = 'running'
                    event._started = time.perf_counter_ns()
            if not cancelled:
                try:
                    operation.execute()
                    state, error_text = 'succeeded', None
                except BaseException as error:
                    state, error_text = 'failed', f'{type(error).__name__}: {error}'
            with self._condition:
                if state != 'succeeded' and self._failure is None:
                    self._failure = error_text
                del self._pending[event._index]
                operation.release()
                event._state, event._error = state, error_text
                event._finished = time.perf_counter_ns()
                self._condition.notify_all()
            del operation, event

    def synchronize(self, timeout=None):
        self._check_process()
        with self._condition:
            if not self._condition.wait_for(lambda: not self._pending, timeout):
                raise TimeoutError('asynchronous runtime still has pending operations')
            if self._failure: raise AsyncExecutionError(self._failure)

    def close(self):
        self._check_process()
        if threading.current_thread() in self._threads:
            raise RuntimeError('cannot close the runtime from its own worker')
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        for thread in self._threads: thread.join()

    def __enter__(self):
        self._check_process()
        with self._condition:
            if self._closed: raise RuntimeError('asynchronous runtime is closed')
        return self

    def __exit__(self, *args):
        self.close()
        if not args or args[0] is None: self.synchronize()
