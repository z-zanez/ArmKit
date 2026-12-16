"""Compiler-created independent tasks on an explicitly owned native pool."""

from dataclasses import dataclass, field
import ctypes
from pathlib import Path
import numpy as np

from .partition import partition
from .pool import _Result, policy_code
from .pool_diagnostics import execution_error
from .runtime import Executable, KernelArtifact, PreparedCall, file_hash, workspace_layout
from .target import Target


@dataclass(frozen=True)
class ParallelArtifact:
    """An unloaded task plan; native workers are created only by bundle loading."""
    kernel: object
    plan: object
    children: tuple
    schedule: object
    pool_library: Path
    pool_sha256: str
    _shared: object = field(default=None, repr=False)

    @property
    def artifact_children(self):
        return self.children if self._shared is None else self._shared[1] + self.children

    @property
    def workspace_offsets(self):
        if self._shared is not None:
            return (0,) * len(self.children)
        return workspace_layout(child.workspace_bytes for child in self.children)[0]

    @property
    def workspace_bytes(self):
        if self._shared is not None:
            return self._shared[0].plan.to_dict()['workspace_bytes']
        return workspace_layout(child.workspace_bytes for child in self.children)[1]

    def export(self, destination):
        from .bundle import export_bundle
        return export_bundle(self, destination)


class _StageArtifact(KernelArtifact):
    def export(self, destination):
        raise TypeError('internal preparation stages require their complete parallel plan')


def compile_parallel(compiler, kernel, backend, schedule, target):
    from .bundle import _elf
    from .pool import build_pool_library
    if any(node.op == 'buffer_input' for node in kernel.inputs):
        raise NotImplementedError('reference kernels require explicit parallel sharing, not output partitioning')
    if backend not in ('llvm', 'c'):
        raise ValueError('backend must be llvm or c')
    plan = partition(kernel, schedule)
    shared = None
    if schedule.shared_packing:
        from .shared_launch import compile_shared_records
        stages, records = compile_shared_records(compiler, kernel, backend, schedule, target)
        compiled = tuple(_StageArtifact(stage.program.kernel, library, saved)
                         for stage, library, saved in records)
        count = len(stages.producers)
        children = compiled[count:]
        shared = stages, compiled[:count]
    else:
        serial = schedule.child_schedule()
        compiled, children = {}, []
        for task in plan.tasks:
            key = task.kernel.digest
            if key not in compiled:
                compiled[key] = compiler.compile(task.kernel, backend=backend,
                                                  schedule=serial, target=target)
            children.append(compiled[key])
        children = tuple(children)
    artifacts = children if shared is None else shared[1] + children
    systems = [_elf(child.library) for child in artifacts]
    if any(child.metadata['metadata']['target'] is not None and system['machine'] != 'aarch64'
           for child, system in zip(artifacts, systems)):
        raise ValueError('Arm kernel compilation did not produce an AArch64 library')
    library = build_pool_library(compiler)
    pool_system = _elf(library)
    if any(system != pool_system for system in systems):
        raise ValueError('kernel and pool libraries require different platforms')
    return ParallelArtifact(kernel, plan, children, schedule, Path(library), file_hash(library), shared)


class ParallelExecutable:
    def __init__(self, kernel, plan, children, pool, schedule, *, shared=None):
        self.kernel, self.plan, self.children = kernel, plan, tuple(children)
        self.pool, self.schedule = pool, schedule
        self._shared = shared
        offsets, size = workspace_layout(child.workspace_bytes for child in self.children)
        if shared is not None:
            offsets = (0,) * len(self.children)
            size = shared[0].plan.to_dict()['workspace_bytes']
        self.workspace_offsets, self.workspace_bytes = offsets, size
        self.metadata = {'kind': 'parallel-task-plan', 'plan': plan.to_dict(),
            'schedule': schedule.to_dict(), 'workspace_bytes': size,
            'children': [str(child.library) for child in self.children],
            'workspace_offsets': list(offsets)}
        if shared is not None:
            self.metadata['preparation_plan'] = dict(shared[0].plan.to_dict(), execution_enabled=True)

    @property
    def artifact_children(self):
        return self.children if getattr(self, '_shared', None) is None else self._shared[1] + self.children

    def _check_target(self, current=None):
        current = current or Target.host()
        for child in dict.fromkeys(self.artifact_children): child._check_target(current)

    def __call__(self, *, outputs=None, workspace=None, **inputs):
        return self.prepare(outputs=outputs, workspace=workspace, **inputs)()

    def _bound_workspace_layout(self, inputs, outputs):
        if not any(getattr(child, '_allocation_demand', None) is not None for child in self.children):
            return self.workspace_offsets, self.workspace_bytes, tuple(child.workspace_bytes for child in self.children)
        sizes = []
        for task, child in zip(self.plan.tasks, self.children):
            bound = task.bind(inputs)
            arrays = tuple(bound[node.attr('name')] for node in child.kernel.inputs)
            destinations = tuple(self.plan.output_view(array, task) for array in outputs)
            sizes.append(child._workspace_requirement(arrays, destinations))
        offsets, size = workspace_layout(sizes)
        return offsets, size, tuple(sizes)

    def _workspace_requirement(self, arrays, outputs):
        if self._shared is not None:
            return self.workspace_bytes
        inputs = dict(zip((node.attr('name') for node in self.kernel.inputs), arrays))
        return self._bound_workspace_layout(inputs, outputs)[1]

    def prepare(self, *, outputs=None, workspace=None, **inputs):
        if getattr(self, '_shared', None) is not None:
            return self.prepare_launch(outputs=outputs, workspace=workspace, **inputs)
        arrays, outputs, workspace = Executable._prepare_buffers(self, inputs, outputs, workspace)
        # Workspaces are byte-addressed; callers may provide any contiguous dtype.
        storage = workspace.reshape(-1).view(np.uint8)
        offsets, _, sizes = self._bound_workspace_layout(inputs, outputs)
        tasks = []
        for task, child, offset, size in zip(self.plan.tasks, self.children, offsets, sizes):
            tasks.append(child.prepare(**task.bind(inputs),
                outputs=tuple(self.plan.output_view(array, task) for array in outputs),
                workspace=storage[offset:offset + size]))
        return PreparedParallelCall(self, arrays, outputs, workspace, tasks)

    def prepare_launch(self, *, outputs=None, workspace=None, buffer_checks='python', dispatch='ctypes', **inputs):
        """Prepare a checked launch whose derived task views remain private."""
        return PreparedLaunch(self, outputs=outputs, workspace=workspace,
                              buffer_checks=buffer_checks, dispatch=dispatch, **inputs)

    def prepare_transfer(self, memory_pool, *, outputs=None, placement=None, workspace=None,
                         buffer_checks='python', dispatch='ctypes', **inputs):
        from .transfer import PreparedTransfer
        return PreparedTransfer(self, memory_pool, outputs=outputs, placement=placement, workspace=workspace,
                                buffer_checks=buffer_checks, dispatch=dispatch, **inputs)


class PreparedParallelCall:
    def __init__(self, executable, arrays, outputs, workspace, tasks):
        self._guard = PreparedCall(executable, arrays, outputs, workspace)
        self._tasks = tuple(tasks)
        self._batch = executable.pool.prepare(self._tasks)

    @property
    def executable(self): return self._guard.executable

    @property
    def inputs(self): return self._guard.inputs

    @property
    def outputs(self): return self._guard.outputs

    @property
    def workspace(self): return self._guard.workspace

    @property
    def tasks(self): return self._tasks

    def __call__(self):
        self.executable.pool._check_process()
        with self._guard._claim():
            self._guard._validate(self.executable.pool.target)
            self._batch(policy=self.executable.schedule.task_policy)
            return self.outputs


class PreparedLaunch:
    """Compiler-owned descriptors, guarded by their external parent buffers.

    Unlike PreparedParallelCall, this object never exposes constituent calls or
    their derived views. All subviews are created and validated during private
    preparation. Parent metadata must remain unchanged, and callers must not
    mutate arrays/underlying allocations concurrently with execution.
    """

    __slots__ = ('_guard', '_batch', '_policy', '_policy_value', '_buffer_checks',
                 '_dispatch_kind', '_metadata_guard', '_native_dispatch', '_choice_fallback')

    def __init__(self, executable, *, outputs=None, workspace=None, buffer_checks='python', dispatch='ctypes', **inputs):
        self._choice_fallback = None
        if type(executable) is not ParallelExecutable:
            raise TypeError('managed launch requires a compiler-created ParallelExecutable')
        if buffer_checks not in ('python', 'native'):
            raise ValueError('buffer_checks must be python or native')
        if dispatch not in ('ctypes', 'native'):
            raise ValueError('dispatch must be ctypes or native')
        if getattr(executable, '_shared', None) is not None:
            from .shared_launch import _SharedBatch
            arrays, outputs, workspace = Executable._prepare_buffers(executable, inputs, outputs, workspace)
            guard = PreparedCall(executable, arrays, outputs, workspace)
            if any(type(a) is not np.ndarray for a in guard._buffers):
                raise TypeError('managed launch requires plain numpy.ndarray buffers; use np.asarray for subclasses')
            self._guard = guard
            self._batch = _SharedBatch(executable, inputs, outputs, workspace)
        elif (executable.schedule.task_policy == 'static'
              and len(executable.children) > len(executable.pool.cpus)
              and executable.workspace_bytes):
            from .static_scratch import StaticScratchBatch
            self._batch = StaticScratchBatch(executable, inputs, outputs, workspace)
            self._guard = self._batch.guard
        else:
            prepared = executable.prepare(outputs=outputs, workspace=workspace, **inputs)
            self._guard, self._batch = prepared._guard, prepared._batch
        if any(type(array) is not np.ndarray for array in self._guard._buffers):
            raise TypeError('managed launch requires plain numpy.ndarray buffers; use np.asarray for subclasses')
        self._policy = executable.schedule.task_policy
        self._policy_value = policy_code(self._policy)
        self._buffer_checks, self._dispatch_kind = buffer_checks, dispatch
        self._metadata_guard, self._native_dispatch = None, None
        if buffer_checks == 'native' or dispatch == 'native':
            from .buffer_guard import prepare_native_guard, prepare_native_dispatch
            pool = self._batch.pool
            with pool._borrow(), self._guard._claim():
                self._guard._validate(pool.target)
                if buffer_checks == 'native':
                    self._metadata_guard = prepare_native_guard(pool.binding_context, self._guard._buffers)
                if dispatch == 'native':
                    staged = self._staged_dispatch
                    descriptors = self._batch._native_stages if staged else self._batch._tasks
                    self._native_dispatch = prepare_native_dispatch(pool.binding_context, pool,
                        descriptors, (self._guard, self._batch), **({'staged': True} if staged else {}))[self._policy_value]

    @property
    def _staged_dispatch(self):
        from .static_scratch import StaticScratchBatch
        return hasattr(self._batch, '_native_stages') and not isinstance(self._batch, StaticScratchBatch)

    @property
    def executable(self): return self._guard.executable

    @property
    def inputs(self): return self._guard.inputs

    @property
    def outputs(self): return self._guard.outputs

    @property
    def workspace(self): return self._guard.workspace

    @property
    def buffer_checks(self): return self._buffer_checks

    @property
    def dispatch(self): return self._dispatch_kind

    def __call__(self):
        pool = self._batch.pool
        # Only the parent arrays are public. Their signatures guard every
        # compiler-derived view; internal call locks need no separate claims.
        guard = self._guard
        pool._acquire_borrow()
        claimed = False
        try:
            if not guard._lock.acquire(False):
                raise RuntimeError('prepared call is already in use')
            claimed = True
            if self._metadata_guard is None:
                guard._validate(pool.target)
            else:
                guard.executable._check_target(pool.target)
                self._metadata_guard()
            if self._native_dispatch is None:
                result = _Result()
                if self._staged_dispatch:
                    stages = self._batch._native_stages
                    status = pool._handle.aks_pool_run_stages(pool._pointer, stages, len(stages), ctypes.byref(result))
                else:
                    tasks = self._batch._tasks
                    status = pool._handle.aks_pool_run(pool._pointer, tasks, len(tasks),
                                                      self._policy_value, ctypes.byref(result))
                if status: raise execution_error(status, result, self._batch)
            else:
                failure = self._native_dispatch()
                if failure is not None: raise execution_error(failure[0], _Result(*failure[1:]), self._batch)
            return guard.outputs
        finally:
            try:
                if claimed: guard._lock.release()
            finally: pool._release_borrow()


def build_parallel(compiler, kernel, backend, schedule, target, pool):
    from .pool import NativePool
    if not isinstance(pool, NativePool):
        raise ValueError('multi-thread compilation requires an explicit NativePool')
    if len(pool.cpus) != schedule.threads:
        pool = pool._worker_view(schedule.threads)
    with pool._borrow():
        if schedule.shared_packing:
            from .shared_launch import build_shared
            return build_shared(compiler, kernel, backend, schedule, target, pool)
        plan = partition(kernel, schedule)
        serial = schedule.child_schedule()
        compiled, children = {}, []
        for task in plan.tasks:
            key = task.kernel.digest
            if key not in compiled:
                compiled[key] = compiler.build(task.kernel, backend=backend, schedule=serial,
                                               target=target or pool.target)
                compiled[key]._check_target(pool.target)
            children.append(compiled[key])
        return ParallelExecutable(kernel, plan, children, pool, schedule)
