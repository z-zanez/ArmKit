"""Capacity-bounded staging with residency across dependent compiled calls."""

import os
import threading
from dataclasses import dataclass

import numpy as np

from .bfloat16 import is_numeric_storage
from .graph import plan_dependencies
from .memory import NumaBufferPool
from .parallel import PreparedLaunch
from .runtime import Executable, PreparedCall


def _merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if start == end:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def _subtract(intervals, covered):
    result = []
    for start, end in _merge(intervals):
        for left, right in _merge(covered):
            if right <= start:
                continue
            if left >= end:
                break
            if left > start:
                result.append((start, left))
            start = max(start, right)
        if start < end:
            result.append((start, end))
    return result


def _span(array):
    return array.ctypes.data, array.ctypes.data + array.nbytes


def _component_lifetimes(calls, components):
    uses = {}
    for group, call in enumerate(calls):
        for array in (*call.inputs, *call.outputs):
            uses.setdefault(id(array), []).append(group)
    return tuple((min(g for a in members for g in uses[id(a)]),
                  max(g for a in members for g in uses[id(a)])) for _, _, members in components)


def _layout(calls, *, reuse_storage=False):
    arrays = tuple({id(a): a for c in calls for a in (*c.inputs, *c.outputs)}.values())
    components = []
    for array in sorted((a for a in arrays if a.nbytes), key=lambda a: a.ctypes.data):
        start, end = _span(array)
        if components and start < components[-1][1]:
            previous = components[-1]
            previous[1] = max(previous[1], end)
            previous[2].append(array)
        else:
            components.append([start, end, [array]])
    size, offsets = 0, [0] * len(components)
    if reuse_storage:
        lifetimes = _component_lifetimes(calls, components)
        active = []
        for index in sorted(range(len(components)), key=lambda i: (*lifetimes[i], i)):
            first, last = lifetimes[index]
            start, end, members = components[index]
            alignment = max(a.dtype.alignment for a in members)
            residue = start % alignment
            width = (end - start + residue + 63) // 64 * 64
            active = [item for item in active if item[2] >= first]
            base = 0
            for left, right, _ in sorted(active):
                if base + width <= left:
                    break
                base = max(base, right)
            offsets[index] = base + residue
            active.append((base, base + width, last))
            size = max(size, base + width)
    else:
        for index, (start, end, _) in enumerate(components):
            size = (size + 63) // 64 * 64 + start % 64
            offsets[index] = size
            size += end - start
    scratch = (size + 63) // 64 * 64
    size = scratch + max(c.executable.workspace_bytes for c in calls)
    return arrays, components, offsets, scratch, size


def _plan_segments(calls, page, capacity, *, reuse_storage=False):
    rounded = lambda size: (size + page - 1) // page * page
    segments, first, peak = [], 0, 0
    while first < len(calls):
        last, selected = first, None
        while last < len(calls):
            candidate = _layout(calls[first:last + 1], reuse_storage=reuse_storage)
            if rounded(candidate[-1]) > capacity:
                break
            selected = candidate
            last += 1
        if selected is None:
            raise MemoryError(f'call {first} exceeds the staging capacity including scratch')
        segments.append((first, last, selected))
        peak = max(peak, rounded(selected[-1]))
        first = last
    return segments, peak


def _copy_views(intervals, arrays, storage, start):
    """Cover byte ranges using owned array slices, never fabricated raw pointers."""
    for left, right in intervals:
        cursor = left
        for array in sorted(arrays, key=lambda a: a.ctypes.data):
            begin, end = _span(array)
            if begin > cursor:
                break
            if end <= cursor:
                continue
            stop = min(end, right)
            public = array.reshape(-1).view(np.uint8)[cursor - begin:stop - begin]
            staged = storage[cursor - start:stop - start]
            yield public, staged
            cursor = stop
            if cursor == right:
                break
        if cursor != right:
            raise ValueError('staging interval is not covered by owned tensor views')


@dataclass(frozen=True)
class _Step:
    group: int
    role: str
    call: object = None
    source: object = None
    destination: object = None
    parents: tuple = ()


def _step_buffers(step):
    if step.call is not None:
        call = step.call
        return getattr(call, 'reads', call.inputs), (*getattr(call, 'writes', call.outputs), call.workspace)
    return (step.source,), (step.destination,)


def _hazard_dependencies(steps):
    accesses = tuple(_step_buffers(step) for step in steps)
    dependencies = []
    for index, (reads, writes) in enumerate(accesses):
        dependencies.append(tuple(prior for prior, (old_reads, old_writes) in enumerate(accesses[:index])
            if (any(np.shares_memory(a, b) for a in old_writes for b in (*reads, *writes)) or
                any(np.shares_memory(a, b) for a in old_reads for b in writes))))
    return tuple(dependencies)


@dataclass(frozen=True)
class _MetadataCheck:
    guards: tuple

    def __call__(self):
        if any(PreparedCall._signature(a) != signature for a, signature in self.guards):
            raise ValueError('transfer graph buffer metadata changed; prepare a new graph')


class PreparedTransferGraph:
    """Stage ordered calls in bounded segments, refreshing live-ins on every replay.

    All tensors are staged explicitly. Aliased contiguous views retain their
    byte offsets. Intermediate writes remain resident until the segment ends;
    public outputs are live final buffers, not per-call snapshots. Scratch and
    staging storage are shared only across ordered lifetimes. Preparation does
    not execute or copy inputs, and no allocation occurs during submission.
    """

    def __init__(self, calls, memory_pool, *, max_staging_bytes, reuse_storage=False,
                 buffer_checks='python', binding_context=None):
        calls = tuple(calls)
        if not calls or any(type(c) not in (PreparedCall, PreparedLaunch) for c in calls):
            raise TypeError('transfer graph requires prepared serial calls or managed launches')
        if not isinstance(memory_pool, NumaBufferPool):
            raise TypeError('transfer graph requires a NumaBufferPool')
        if type(max_staging_bytes) is not int or max_staging_bytes < 0:
            raise ValueError('max_staging_bytes must be a nonnegative integer')
        if type(reuse_storage) is not bool:
            raise TypeError('reuse_storage must be bool')
        if buffer_checks not in ('python', 'native'):
            raise ValueError('buffer_checks must be python or native')
        if buffer_checks == 'python' and binding_context is not None:
            raise ValueError('binding_context requires native buffer_checks')
        if buffer_checks == 'native':
            from .buffer_guard import _require_runtime
            _require_runtime(binding_context)
        for call in calls:
            if type(call) is PreparedCall and type(call.executable) is not Executable:
                raise TypeError('transfer graph requires a compiled executable')
            guard = call._guard if type(call) is PreparedLaunch else call
            guard._validate(call.executable.pool.target if type(call) is PreparedLaunch else None)
            if any(type(a) is not np.ndarray or not a.flags.c_contiguous or not is_numeric_storage(a.dtype)
                   for a in (*call.inputs, *call.outputs)):
                raise TypeError('transfer graph tensors must be plain contiguous numeric arrays')
        self._dependency_plan = plan_dependencies(calls)
        page = memory_pool.allocator._page_size
        segments, peak = _plan_segments(calls, page, max_staging_bytes, reuse_storage=reuse_storage)
        arena = memory_pool.zeros(peak, np.uint8)
        self._original_calls = calls
        self._outputs = tuple(c.outputs for c in calls)
        self._reuse_storage = reuse_storage
        self._steps, self._segments, self._storage_lifetimes = self._prepare(calls, segments, arena, reuse_storage)
        self._hazards = _hazard_dependencies(self._steps)
        # Cached hazards remain valid only while public and staged views retain
        # their addresses, layouts and permissions, including shared scratch.
        buffers = {id(a): a for c in calls for a in (*c.inputs, *c.outputs, c.workspace)}
        self._guards = tuple((a, PreparedCall._signature(a)) for a in buffers.values())
        staged = {id(a): a for step in self._steps for arrays in _step_buffers(step) for a in arrays
                  if id(a) not in buffers}
        self._hazard_guards = tuple((a, PreparedCall._signature(a)) for a in staged.values())
        all_guards = (*self._guards, *self._hazard_guards)
        self._buffer_checks = buffer_checks
        if buffer_checks == 'native':
            from .buffer_guard import prepare_native_guard
            self._metadata_guard = prepare_native_guard(binding_context, (a for a, _ in all_guards))
            self._operation_checks = (self._metadata_guard,) * len(self._steps)
        else:
            self._metadata_guard = _MetadataCheck(all_guards)
            snapshots = {id(a): (a, signature) for a, signature in all_guards}
            # Retain original public guards on every operation, and reuse the
            # prepared signatures of its own staged/copy views. No graph owner
            # is captured, so completed operations cannot retain the graph.
            public_ids = {id(a) for a, _ in self._guards}
            self._operation_checks = tuple(_MetadataCheck((*self._guards,
                *(snapshots[index] for index in dict.fromkeys(id(a) for arrays in _step_buffers(step)
                    for a in arrays) if index not in public_ids))) for step in self._steps)
        from .async_runtime import AsyncRuntime
        requests, pools = [], {}
        # Requests retain buffers and prepared calls, never a graph/runtime or
        # completion event. Per-submission dependencies are supplied separately.
        for step, validation in zip(self._steps, self._operation_checks):
            if step.call is None:
                request = AsyncRuntime._copy_request(step.source, step.destination,
                                                     parents=step.parents, validation=validation)
            else:
                request, pool = AsyncRuntime._describe_compute(step.call, parents=step.parents, validation=validation)
                if pool is not None: pools[id(pool)] = (pool, tuple(pool.cpus))
            requests.append(request)
        self._requests, self._request_pools = tuple(requests), tuple(pools.values())
        self._arena = arena
        self._staging_bytes, self._capacity = peak, max_staging_bytes
        self._pid, self._lock, self._events = os.getpid(), threading.Lock(), ()

    @staticmethod
    def _prepare(calls, segments, arena, reuse_storage):
        steps, descriptions, storage_lifetimes, previous = [], [], [], ()
        for first, last, (arrays, components, offsets, scratch, size) in segments:
            uploads, downloads, views, owners = {}, {}, {}, {}
            lifetimes = _component_lifetimes(calls[first:last], components)
            residence = tuple((first + begin, first + end if reuse_storage else last - 1, offset, stop - start)
                for (begin, end), offset, (start, stop, _) in zip(lifetimes, offsets, components))
            storage_lifetimes.append(residence)
            for index, ((start, end, members), offset) in enumerate(zip(components, offsets)):
                storage = arena[offset:offset + end - start]
                for a in members:
                    views[id(a)] = np.ndarray(a.shape, dtype=a.dtype, buffer=storage,
                                             offset=a.ctypes.data - start, strides=a.strides)
                    owners[id(a)] = index
                written, live = [], []
                read_arrays, write_arrays = [], []
                initial = None
                for group in range(first, last):
                    call = calls[group]
                    reads = [a for a in call.inputs if owners.get(id(a)) == index]
                    writes = [a for a in getattr(call, 'writes', call.outputs) if owners.get(id(a)) == index]
                    if initial is None and (reads or writes):
                        initial = group
                    live = _merge([*live, *_subtract([_span(a) for a in reads], written)])
                    written = _merge([*written, *(_span(a) for a in writes)])
                    read_arrays.extend(reads)
                    write_arrays.extend(writes)
                uploads.setdefault(initial, []).extend(_copy_views(live, read_arrays, storage, start))
                release = residence[index][1]
                downloads.setdefault(release, []).extend(_copy_views(written, write_arrays, storage, start))
            for array in arrays:
                if not array.nbytes:
                    views[id(array)] = np.empty(array.shape, dtype=array.dtype)
            segment_start = len(steps)
            for group in range(first, last):
                for index, (public, staged) in enumerate(uploads.get(group, ())):
                    steps.append(_Step(group, f'input:{index}', source=public, destination=staged,
                                       parents=previous))
                call = calls[group]
                inputs = {node.attr('name'): views[id(a)] for node, a in zip(call.executable.kernel.inputs, call.inputs)}
                outputs = tuple(views[id(a)] for a in call.outputs)
                workspace = arena[scratch:scratch + call.executable.workspace_bytes]
                if type(call) is PreparedLaunch:
                    staged_call = call.executable.prepare_launch(**inputs, outputs=outputs, workspace=workspace,
                        buffer_checks=call._buffer_checks, dispatch=call._dispatch_kind)
                else:
                    staged_call = call.executable.prepare(**inputs, outputs=outputs, workspace=workspace)
                steps.append(_Step(group, 'compute', call=staged_call, parents=previous))
                computed = tuple(i for i in range(segment_start, len(steps)) if steps[i].call is not None)
                for index, (public, staged) in enumerate(downloads.get(group, ())):
                    steps.append(_Step(group, f'output:{index}', source=staged, destination=public,
                                       parents=computed))
            # Empty tensors still require an execution-order boundary.
            previous = tuple(range(segment_start, len(steps)))
            descriptions.append((first, last, size))
        return tuple(steps), tuple(descriptions), tuple(storage_lifetimes)

    @property
    def original_calls(self): return self._original_calls

    @property
    def outputs(self): return self._outputs

    @property
    def dependency_plan(self): return self._dependency_plan

    @property
    def staging_bytes(self): return self._staging_bytes

    @property
    def max_staging_bytes(self): return self._capacity

    @property
    def segments(self): return self._segments

    @property
    def reuse_storage(self): return self._reuse_storage

    @property
    def buffer_checks(self): return self._buffer_checks

    @property
    def storage_lifetimes(self): return self._storage_lifetimes

    @property
    def operation_count(self): return len(self._steps)

    @property
    def copy_bytes(self): return sum(s.source.nbytes for s in self._steps if s.call is None)

    def _validate(self):
        if os.getpid() != self._pid:
            raise RuntimeError('prepare a new transfer graph after fork')
        self._metadata_guard()
