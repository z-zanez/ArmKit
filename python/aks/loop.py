"""Compact nested native loops over prepared scalar or managed call templates."""

from dataclasses import dataclass
import ctypes
import os

import numpy as np
try:
    from numpy.exceptions import TooHardError
except ImportError:
    from numpy import TooHardError

from .pool import PreparedBatch, PreparedSequence, PoolError, _Task, policy_code
from .runtime import PreparedCall, permits_inplace


class _LoopTask(ctypes.Structure):
    _fields_ = [('task', _Task), ('input_count', ctypes.c_uint64), ('output_count', ctypes.c_uint64),
                ('stride_count', ctypes.c_uint64), ('deltas', ctypes.POINTER(ctypes.c_int64))]


class _LoopNode(ctypes.Structure):
    _fields_ = [('kind', ctypes.c_uint32), ('axis', ctypes.c_uint32), ('count', ctypes.c_uint64),
                ('start', ctypes.c_int64), ('step', ctypes.c_int64), ('tasks', ctypes.POINTER(_LoopTask)),
                ('task_count', ctypes.c_uint64), ('policy', ctypes.c_uint32)]


@dataclass(frozen=True)
class Loop:
    axis: int
    count: int
    body: tuple
    start: int = 0
    step: int = 1

    def __post_init__(self):
        object.__setattr__(self, 'body', tuple(self.body))
        if type(self.axis) is not int or not 0 <= self.axis < 64:
            raise ValueError('loop axis must be an integer in [0, 64)')
        if type(self.count) is not int or not 0 <= self.count < 2**64:
            raise ValueError('loop count must be a nonnegative uint64')
        if type(self.start) is not int or type(self.step) is not int:
            raise ValueError('loop start and step must be integers')
        for value in (self.start, self.step, self.start+self.step*max(0, self.count-1)):
            if type(value) is not int or not -2**63 <= value < 2**63:
                raise ValueError('loop index arithmetic exceeds int64')


@dataclass(frozen=True)
class LoopBinding:
    """Allocation parent and byte increments per enclosing induction index."""
    parent: object
    deltas: tuple

    def __post_init__(self):
        object.__setattr__(self, 'deltas', tuple(self.deltas))
        if any(type(d) is not int or not -2**63 <= d < 2**63 for d in self.deltas):
            raise ValueError('loop deltas must be int64 byte offsets')
        if (type(self.parent) is not np.ndarray or self.parent.dtype.hasobject or
                not (self.parent.flags.c_contiguous or self.parent.flags.f_contiguous)):
            raise ValueError('loop allocation parent must be a contiguous object-free ndarray')


@dataclass(frozen=True)
class LoopCall:
    call: object
    inputs: tuple = ()
    outputs: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, 'inputs', tuple(self.inputs))
        object.__setattr__(self, 'outputs', tuple(self.outputs))


def _bounds(array):
    pointer = array.ctypes.data
    if not array.size: return pointer, pointer
    steps = tuple((n-1)*s for n, s in zip(array.shape, array.strides))
    return pointer+sum(min(0, s) for s in steps), pointer+sum(max(0, s) for s in steps)+array.itemsize


def _offsets(deltas, active):
    low = high = 0
    for axis, delta in enumerate(deltas):
        if delta and axis not in active: raise ValueError('loop binding references an inactive axis')
        left, right = active.get(axis, (0, 0))
        low += min(delta*left, delta*right)
        high += max(delta*left, delta*right)
        if low < -2**63 or high >= 2**63: raise ValueError('loop address arithmetic exceeds int64')
    return low, high


def _aliases(left, right, active):
    a, ad = left
    b, bd = right
    if not a.size or not b.size: return False
    al, ah = _bounds(a)
    bl, bh = _bounds(b)
    low, high = _offsets(tuple(x-y for x, y in zip(ad, bd)), active)
    return al+low < bh and ah+high > bl


def _same(left, right):
    a, ad = left
    b, bd = right
    return ad == bd and a.ctypes.data == b.ctypes.data and a.shape == b.shape and a.dtype == b.dtype and a.strides == b.strides


def _swept(array, binding, active):
    if binding is None or not array.size: return array
    axes = [(delta, *active[axis]) for axis, delta in enumerate(binding.deltas) if delta]
    offset = array.ctypes.data-binding.parent.ctypes.data+sum(d*lo for d, lo, hi in axes)
    # Use a conservative superset of indices for non-unit induction steps.
    try:
        return np.ndarray(tuple(hi-lo+1 for d, lo, hi in axes)+array.shape,
            array.dtype, buffer=binding.parent, offset=offset,
            strides=tuple(d for d, lo, hi in axes)+array.strides)
    except (ValueError, OverflowError):
        low, high = _offsets(binding.deltas, active)
        begin, end = _bounds(array)
        return np.ndarray((end+high-begin-low,), 'u1', buffer=binding.parent,
                          offset=begin+low-binding.parent.ctypes.data)


class _NativeLoop:
    def __init__(self, pool, nodes, axes):
        self._handle, self._pid = pool._handle, os.getpid()
        self._pointer = ctypes.c_void_p()
        status = self._handle.aks_loop_create(nodes, len(nodes), axes, ctypes.byref(self._pointer))
        if status: raise PoolError(status)

    def __del__(self):
        if getattr(self, '_pointer', None) and os.getpid() == self._pid:
            self._handle.aks_loop_destroy(self._pointer)


class PreparedLoop(PreparedSequence):
    """One pool submission; metadata scales with templates, not loop trips.

    Input/output pointers move by affine byte offsets. Shape and element strides
    stay fixed. Use separate LoopCalls for first/last/tail kernel variants.
    Return values are template output views, not snapshots of every iteration.
    """

    def __init__(self, pool, body, *, buffer_checks='python', dispatch='ctypes'):
        from .parallel import PreparedLaunch
        if dispatch not in ('ctypes', 'native'): raise ValueError('dispatch must be ctypes or native')
        if not hasattr(pool._handle, 'aks_loop_create'):
            raise NotImplementedError('this AOT pool predates compact loops; use a current pool')
        body, flattened, axes = tuple(body), [], set()

        def inventory(nodes, active):
            count = 0
            for node in nodes:
                if type(node) is Loop:
                    if node.axis in active: raise ValueError('nested loops must use distinct active axes')
                    axes.add(node.axis)
                    count += node.count*inventory(node.body, active | {node.axis})
                elif type(node) is LoopCall:
                    if type(node.call) not in (PreparedCall, PreparedLaunch):
                        raise TypeError('loop calls require a prepared serial call or managed launch')
                    flattened.append(node.call)
                    count += 1
                else: raise TypeError('loop body requires Loop or LoopCall')
                if count >= 2**64: raise ValueError('expanded loop call count exceeds uint64')
            return count

        self.call_count = inventory(body, set())
        width = max(axes, default=-1)+1
        # Reuse the proven ownership, target, metadata and managed launch guards.
        super().__init__(pool, flattened, buffer_checks=buffer_checks, dispatch='ctypes')
        self._body, self._retained_loop, self._parents = body, [], []
        self._region_reads, self._region_writes = [], []
        nodes, footprints = [], []
        zero = (0,)*width

        def bindings(call, specifications, arrays, active, writable=False, access=None):
            specifications = specifications or (None,)*len(arrays)
            if len(specifications) != len(arrays): raise ValueError('one loop binding is required per operand')
            result = []
            for index, (array, binding) in enumerate(zip(arrays, specifications)):
                writing = writable if type(writable) is bool else index in writable
                if binding is None:
                    deltas = zero
                else:
                    if type(binding) is not LoopBinding or len(binding.deltas) != width:
                        raise ValueError('loop binding delta rank differs from loop axes')
                    deltas = binding.deltas
                    if any(d % array.itemsize for d in deltas):
                        raise ValueError('loop deltas must preserve element alignment')
                    low, high = _offsets(deltas, active)
                    begin, end = _bounds(array)
                    parent_begin, parent_end = _bounds(binding.parent)
                    if array.size and not parent_begin <= begin+low <= end+high <= parent_end:
                        raise ValueError('loop operand exceeds its allocation parent')
                    if writing and not binding.parent.flags.writeable:
                        raise ValueError('loop output parent must be writable')
                    self._parents.append(binding.parent)
                low, high = _offsets(deltas, active)
                begin, end = _bounds(array)
                if not 0 <= begin+low <= end+high <= 2**(ctypes.sizeof(ctypes.c_void_p)*8)-1:
                    raise ValueError('loop operand address exceeds uintptr')
                if access is None or index in access:
                    if array.size: footprints.append((begin+low, end+high))
                    (self._region_writes if writing else self._region_reads).append(_swept(array, binding, active))
                result.append((array, deltas))
            return result

        def stages(node, active):
            call = node.call
            preparation_inputs = getattr(call.executable, '_preparation_inputs', None) if type(call) is PreparedCall else None
            from .access import input_accesses
            kernel = getattr(call.executable, 'kernel', None)
            modified = ({i for i, record in enumerate(input_accesses(kernel)) if record.write}
                        if kernel is not None else set())
            mapped_inputs = bindings(call, node.inputs, call.inputs, active, writable=modified, access=preparation_inputs)
            mapped_outputs = bindings(call, node.outputs, call.outputs, active, True,
                                     access=() if preparation_inputs is not None else None)
            reads = mapped_inputs if preparation_inputs is None else [mapped_inputs[i] for i in preparation_inputs]
            writes = mapped_outputs + [mapped_inputs[i] for i in sorted(modified)] if preparation_inputs is None else []
            reference_writes = {id(mapped_inputs[i]) for i in modified}
            for i, output in enumerate(writes):
                if any(_aliases(output, prior, active) for prior in writes[:i]):
                    raise ValueError('loop outputs can overlap during iteration')
                for source in reads:
                    self_reference = output is source and id(output) in reference_writes
                    if _aliases(output, source, active) and not (self_reference or _same(output, source) and permits_inplace(call.executable.kernel)):
                        raise ValueError('loop input/output overlap requires identical pointwise bindings')
            roots = mapped_inputs+mapped_outputs

            def derived(array):
                candidates = []
                for root, delta in roots:
                    if array is root or (array.size and root.size and np.shares_memory(array, root)):
                        candidates.append(delta)
                if any(candidate != candidates[0] for candidate in candidates):
                    raise ValueError('overlapping loop operands have incompatible address steps')
                return candidates[0] if candidates else zero

            if type(call) is PreparedCall:
                groups = (([call], 2),)
            else:
                batch = call._batch
                if hasattr(batch, '_native_stages'):
                    # Shared-packing stages expose only private retained serial views.
                    records = iter(batch._retained)
                    groups = tuple(([next(records) for _ in range(stage.count)], stage.policy)
                                   for stage in batch._native_stages)
                else:
                    groups = ((batch.calls, call._policy_value),)
            result = 0
            for records, policy in groups:
                descriptors = []
                for record in records:
                    deltas = tuple(d for a in (*record.inputs, *record.outputs) for d in derived(a))
                    delta_array = (ctypes.c_int64*len(deltas))(*deltas)
                    task = _Task(ctypes.cast(record.executable._call, ctypes.c_void_p), record._inputs,
                                 record._outputs, record._strides, record.workspace.ctypes.data)
                    descriptors.append(_LoopTask(task, len(record.inputs), len(record.outputs), len(record._strides), delta_array))
                    self._retained_loop.extend((record, delta_array))
                array = (_LoopTask*len(descriptors))(*descriptors)
                nodes.append(_LoopNode(0, 0, 0, 0, 0, array, len(array), policy))
                self._retained_loop.append(array)
                result += len(array)
            return result

        def lower(sequence, active):
            count = 0
            for node in sequence:
                if type(node) is Loop:
                    nodes.append(_LoopNode(1, node.axis, node.count, node.start, node.step, None, 0, 0))
                    end = node.start+node.step*max(0, node.count-1)
                    count += node.count*lower(node.body, {**active, node.axis: (min(node.start, end), max(node.start, end))})
                    nodes.append(_LoopNode(2, 0, 0, 0, 0, None, 0, 0))
                else: count += stages(node, active)
                if count >= 2**64: raise ValueError('expanded loop task count exceeds uint64')
            return count

        with pool._borrow(), self._claim_all():
            self._validate_metadata()
            self.task_count = lower(body, {})
            scratch = tuple(_bounds(call.workspace) for call in flattened if call.workspace.size)
            self._region_writes.extend(call.workspace for call in flattened if call.workspace.size)
            if any(a < d and b > c for a, b in scratch for c, d in footprints):
                raise ValueError('loop workspace overlaps a swept tensor region')
            self._nodes = (_LoopNode*len(nodes))(*nodes)
            self._loop = _NativeLoop(pool, self._nodes, width)
            self.descriptor_count = len(nodes)
            self.template_task_count = sum(node.task_count for node in nodes)
            self._dispatch_kind = dispatch
            if dispatch == 'native':
                from .buffer_guard import prepare_native_loop_dispatch
                self._native_dispatch = prepare_native_loop_dispatch(pool.binding_context, pool, self._loop, self._calls)
        self._retain_buffer_metadata(self._parents)

    def _dispatch(self, policy, result):
        return self.pool._handle.aks_pool_run_loop(self.pool._pointer, self._loop._pointer, ctypes.byref(result))

    def inspect_preparations(self, *, compiler=None, write_scope='submission'):
        """Analyze safe per-submission packing hoists without compiling stages."""
        from .loop_preparation import inspect_loop_preparations
        return inspect_loop_preparations(self, compiler=compiler, write_scope=write_scope)


class PreparedRegions(PreparedSequence):
    """Independent serial loop bodies executed as coarse native pool tasks."""

    inspect_preparations = PreparedLoop.inspect_preparations

    def __init__(self, pool, loops, *, buffer_checks='python', dispatch='ctypes'):
        if dispatch not in ('ctypes', 'native'): raise ValueError('dispatch must be ctypes or native')
        if not hasattr(pool._handle, 'aks_loop_region_task'):
            raise NotImplementedError('this AOT pool predates coarse regions; use a current pool')
        loops = tuple(loops)
        if any(type(loop) is not PreparedLoop or loop.pool is not pool for loop in loops):
            raise ValueError('regions require prepared loops from the same pool')
        if len({id(loop) for loop in loops}) != len(loops): raise ValueError('region loops must be distinct')
        for i, loop in enumerate(loops):
            with pool._borrow(), loop._claim_all(): loop._validate_metadata()
            if any(node.task_count and node.policy != 2 for node in loop._nodes):
                raise ValueError('regions require serial-only loop members')
            for prior in loops[:i]:
                pairs = [(a, b) for a in loop._region_writes for b in (*prior._region_reads, *prior._region_writes)]
                pairs.extend((a, b) for a in loop._region_reads for b in prior._region_writes)
                try:
                    overlap = any(np.shares_memory(a, b, max_work=10000) for a, b in pairs)
                except TooHardError:
                    overlap = True
                if overlap: raise ValueError('parallel regions have overlapping writes, inputs or scratch')
        calls = tuple(call for loop in loops for call in loop._calls)
        super().__init__(pool, calls, buffer_checks=buffer_checks, dispatch='ctypes')
        self._claim_locks = tuple({id(lock): lock for lock in (
            *self._claim_locks, *(lock for loop in loops for lock in loop._claim_locks))}.values())
        self.loops = loops
        self.expanded_tasks = sum(loop.task_count for loop in loops)
        self.task_count = len(loops)
        self._tasks = (_Task*len(loops))()
        with pool._borrow(), self._claim_all():
            for index, loop in enumerate(loops):
                status = pool._handle.aks_loop_region_task(loop._loop._pointer, ctypes.byref(self._tasks[index]))
                if status: raise PoolError(status)
        self._retain_buffer_metadata(tuple(array for loop in loops for array in loop._buffers))
        if dispatch == 'native':
            from .buffer_guard import prepare_native_dispatch
            self._native_dispatch = prepare_native_dispatch(pool.binding_context, pool, self._tasks, (loops, calls))

    _policy_code = staticmethod(policy_code)

    def _dispatch(self, policy, result):
        return PreparedBatch._dispatch(self, policy, result)

    def __call__(self, *, policy='static'):
        return PreparedBatch.__call__(self, policy=policy)
