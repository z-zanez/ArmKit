"""Guarded invocation-local shared packing for source grid prepared calls."""
import ctypes
from dataclasses import dataclass, replace
import math
import threading

import numpy as np

from .grid_launch import _GridPointer, _GridStage, _NativeGraphSequence, _NativeGrid
from .pool import PreparedBatch, _Task
from .runtime import PreparedCall


@dataclass(frozen=True, eq=False)
class CompiledSharedPacking:
    """Loaded stages have identity semantics, like their native library handles."""
    lowering: object
    binaries: tuple
    target: object
    domain: object = None

    @property
    def shared_extent(self):
        return (self.lowering.shared_bytes + 63) // 64 * 64

    def workspace_bytes(self, workers):
        return self.lowering.resources(workers)['workspace_bytes']


def supports_shared_runtime(handle):
    required = ('aks_pool_run_graph_sequence', 'aks_pool_run_graph_sequence_bound',
                'aks_graph_sequence_create', 'aks_graph_sequence_destroy',
                'aks_graph_destroy', 'aks_grid_create', 'aks_grid_create_slots', 'aks_pool_run_grid_bound')
    return all(hasattr(handle, name) for name in required)


def require_shared_runtime(pool):
    if not supports_shared_runtime(pool._handle):
        raise NotImplementedError('shared packing requires graph sequences and bounded grid slots')


def stage_sources(plan, compiler, backend, target):
    from .preparation_lowering import PreparationStage, emit_preparation_stage
    for index, program in enumerate((*plan.preparations, plan.computation)):
        role = 'compute' if index == len(plan.preparations) else 'prepare'
        stage = PreparationStage(role, index, None, program)
        source = emit_preparation_stage(stage, backend)
        metadata = compiler._source_metadata(program, backend, target, source)
        metadata.update(preparation_stage=dict(role=role, task=index), shared_grid_stage=True)
        yield stage, source, metadata


def compile_shared_grid(compiled, *, _plan=None):
    """Internal integration entry; automatic selection is a separate compiler policy."""
    from .grid_shared_packing import lower
    from .grid_shared_artifact import compile_shared_artifact
    from .resources import compilation_resources
    if compiled._shared is not None:
        return compiled
    if compiled.core.schedule is None:
        raise NotImplementedError('shared packing requires one serial SME program')
    pool = compiled._get_pool()
    with pool._borrow(), compilation_resources(compiled.function.resources):
        require_shared_runtime(pool)
        compiler = compiled.function.compiler
        target = compiled.function.target or pool.target
        plan = _plan if _plan is not None else lower(compiled.kernel, compiled.core.schedule, target, compiled.grid)
        if plan is None:
            raise NotImplementedError('grid has no provably shareable packed reads')
        artifact = compile_shared_artifact(plan, compiler, compiled.core.backend, target)
        shared = artifact.load(current_target=pool.target)
    return replace(compiled, _shared=shared)


class PreparedSharedGrid(PreparedBatch):
    """Uses ordinary prepared-batch metadata, ownership and cancellation guards."""

    def __init__(self, compiled, pool, arrays, outputs, workspace):
        shared = compiled._shared
        plan, binaries = shared.lowering, shared.binaries
        count, slots = math.prod(compiled.grid), min(math.prod(compiled.grid), len(pool.cpus))
        if not count or workspace.nbytes < shared.workspace_bytes(len(pool.cpus)):
            raise ValueError('shared grid workspace is too small')
        alignment = (-workspace.ctypes.data) % 64
        packed = workspace[alignment:alignment + plan.shared_bytes]
        private = workspace[alignment + shared.shared_extent:]
        retained, groups, graphs = [packed, private], {}, []

        def task(binary, inputs, rules, strides, destinations, destination_rules, scratch, step):
            native_in = (ctypes.c_void_p * len(inputs))(*inputs)
            native_rules = (_GridPointer * len(rules))(*rules)
            native_strides = (ctypes.c_int64 * len(strides))(*strides)
            native_out = (ctypes.c_void_p * len(destinations))(*destinations)
            native_out_rules = (_GridPointer * len(destination_rules))(*destination_rules)
            descriptor = _Task(ctypes.cast(binary._call, ctypes.c_void_p), native_in, native_out,
                               native_strides, scratch)
            retained.extend((native_in, native_rules, native_strides, native_out, native_out_rules))
            return _GridStage(descriptor, native_rules, len(inputs), native_out_rules,
                              len(destinations), step, None, 0)

        for read, program, binary in zip(plan.reads, plan.preparations, binaries):
            inputs, rules, strides = [], [], []
            for node in program.kernel.inputs:
                name = node.attr('name')
                if name == '_aks_unused_operand':
                    inputs.append(0); rules.append(_GridPointer(0, -1))
                    strides.extend([0] * len(node.shape))
                elif name == '_aks_shared_iteration':
                    inputs.append(0); rules.append(_GridPointer(0, len(read.axes)))
                elif name.startswith('_aks_grid_id_'):
                    axis = int(name.rsplit('_', 1)[1])
                    inputs.append(0); rules.append(_GridPointer(0, read.axes.index(axis)))
                else:
                    array = arrays[name]
                    inputs.append(array.ctypes.data); rules.append(_GridPointer(0, -1))
                    strides.extend(s // array.itemsize for s in array.strides)
            descriptor = task(binary, inputs, rules, strides, [0] * len(program.kernel.outputs),
                [_GridPointer(0, -1) for _ in program.kernel.outputs], packed.ctypes.data + read.base, read.bytes)
            groups.setdefault(read.grid, []).append(descriptor)
        inputs, rules, strides = [], [], []
        for node in compiled.kernel.inputs:
            name = node.attr('name')
            if name.startswith('_aks_grid_id_'):
                inputs.append(0); rules.append(_GridPointer(0, int(name.rsplit('_', 1)[1])))
            else:
                array = arrays[name]
                inputs.append(array.ctypes.data); rules.append(_GridPointer(0, -1))
                strides.extend(s // array.itemsize for s in array.strides)
        inputs.append(packed.ctypes.data); rules.append(_GridPointer(0, -1))
        if binaries[-1].metadata['metadata'].get('abi', 2) == 3:
            strides.extend(s // array.itemsize for array in outputs for s in array.strides[len(compiled.grid):])
        output_rules = [_GridPointer(math.prod(node.shape) * np.dtype(node.dtype.numpy_name).itemsize, -1)
                        for node in compiled.kernel.outputs]
        compute = task(binaries[-1], inputs, rules, strides, [a.ctypes.data for a in outputs],
                       output_rules, private.ctypes.data, plan.private_stride)
        with pool._borrow():
            for binary in binaries:
                binary._check_target(pool.target)
            if shared.domain is not None:
                from .grid_shared_domain import launch
                self._sequence, count = launch(pool, shared, groups, compute, private, retained)
            else:
                for shape, descriptors in groups.items():
                    stages = (_GridStage * len(descriptors))(*descriptors)
                    graphs.append(_NativeGrid(pool, stages, shape))
                stages = (_GridStage * 1)(compute)
                graphs.append(_NativeGrid(pool, stages, compiled.grid, slots=slots))
                self._sequence = _NativeGraphSequence(pool, graphs)
        self.task_count = count + sum(math.prod(r.grid) for r in plan.reads)
        if shared.domain is not None:
            self.task_count = count
        self._pool, self._calls, self._unique_calls = pool, (), ()
        self._outputs, self._executables = tuple(outputs), binaries
        self._buffers = tuple({id(a): a for a in (*arrays.values(), *outputs, workspace)}.values())
        self._signatures = tuple(PreparedCall._signature(a) for a in self._buffers)
        self._buffer_checks, self._metadata_guard = 'python', None
        self._dispatch_kind, self._native_dispatch, self._native_replay = 'ctypes', None, None
        self._lock = threading.Lock()
        self._claim_locks = (self._lock,)
        self._retained = retained
        self._compiled = compiled

    def _dispatch(self, policy, result):
        return self.pool._handle.aks_pool_run_graph_sequence(self.pool._pointer,
            self._sequence._pointer, ctypes.byref(result))
