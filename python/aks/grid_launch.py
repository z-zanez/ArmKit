"""Compact NumPy/DLPack grid binding using the native ready-graph runtime."""

from contextlib import ExitStack
import ctypes
import json
import math
import os
import threading

import numpy as np

from .pool import PreparedBatch, PoolError, _Task


class _GridPointer(ctypes.Structure):
    _fields_ = [('byte_step', ctypes.c_uint64), ('coordinate_axis', ctypes.c_int32)]


class _GridStage(ctypes.Structure):
    _fields_ = [('task', _Task), ('inputs', ctypes.POINTER(_GridPointer)),
                ('input_count', ctypes.c_uint64), ('outputs', ctypes.POINTER(_GridPointer)),
                ('output_count', ctypes.c_uint64), ('workspace_step', ctypes.c_uint64),
                ('dependencies', ctypes.POINTER(ctypes.c_uint64)), ('dependency_count', ctypes.c_uint64)]


class _GridBinding(ctypes.Structure):
    _fields_ = [('tasks', ctypes.POINTER(_Task)), ('count', ctypes.c_uint64)]


class _NativeGraphSequence:
    """Internal native barrier between invocation preparation and compute grids."""

    def __init__(self, pool, graphs):
        self._graphs = tuple(graphs)
        self._handle, self._pid = pool._handle, os.getpid()
        self._pointer = ctypes.c_void_p()
        handles = (ctypes.c_void_p * len(self._graphs))(*(g._pointer for g in self._graphs))
        status = self._handle.aks_graph_sequence_create(handles, len(handles), ctypes.byref(self._pointer))
        if status:
            raise PoolError(status)

    def __del__(self):
        if getattr(self, '_pointer', None) and os.getpid() == self._pid:
            self._handle.aks_graph_sequence_destroy(self._pointer)


class _NativeGrid:
    def __init__(self, pool, stages, shape, *, slots=None):
        self.stages = stages
        self._handle, self._pid = pool._handle, os.getpid()
        self._pointer = ctypes.c_void_p()
        extents = (ctypes.c_uint64 * len(shape))(*shape)
        if slots is not None:
            status = self._handle.aks_grid_create_slots(stages, len(stages), extents, len(shape),
                slots, ctypes.byref(self._pointer))
        else:
            status = self._handle.aks_grid_create(stages, len(stages), extents, len(shape), ctypes.byref(self._pointer))
        if status: raise PoolError(status)

    def __del__(self):
        if getattr(self, '_pointer', None) and os.getpid() == self._pid:
            self._handle.aks_graph_destroy(self._pointer)


class PreparedCompactGrid(PreparedBatch):
    """Only program zero has Python calls; native wiring expands the whole grid.

    Source ownership and parent buffer contracts must already be validated by
    CompiledGrid. Actual first-program views determine local dependency hazards;
    compiler root identities determine increments, including zero-sized views.
    """

    def __init__(self, pool, compiled, calls):
        from .graph import plan_dependencies
        from .grid_tensor_plan import grid_template

        from .grid_composition import _BoundProgram
        bound = calls if type(calls) is _BoundProgram else None
        calls = tuple(calls)
        from .grid_launch_layout import launch_layout, launch_identity
        layout = launch_layout(compiled)
        spec = grid_template(compiled) if layout is None else None
        task_count = len(spec['tasks']) if layout is None else len(layout.pointers)
        program_stride = spec['program_stride'] if layout is None else layout.program_stride
        from .grid_budget import pool_storage
        reuse = pool_storage(pool).slot_workspace
        if not calls or len(calls) != task_count:
            raise ValueError('grid template stage count differs from prepared calls')
        if (layout is not None and layout.dependencies is not None and bound is not None
                and bound.owner is compiled.core.executable):
            dependencies = layout.dependencies
        else:
            dependencies = (compiled.core.executable.execution_dependencies(calls)
                            if compiled.core.schedule is None else plan_dependencies(calls))
        if layout is None:
            ordinary_count = len(spec['inputs'])
            output_end = ordinary_count + len(spec['outputs'])
            coordinate_root = output_end + len(spec['temporaries'])

        def pointer(view):
            root = view['root']
            if root == coordinate_root:
                return _GridPointer(0, view['origin'][1])
            if root < ordinary_count:
                return _GridPointer(0, -1)
            if root < output_end:
                node = compiled.kernel.outputs[root - ordinary_count]
                return _GridPointer(math.prod(node.shape) * np.dtype(node.dtype.numpy_name).itemsize, -1)
            return _GridPointer(spec['program_stride'], -2 if reuse else -1)

        stages, retained = [], []
        with pool._borrow(), ExitStack() as claims:
            for call in calls:
                claims.enter_context(call._claim())
                call._validate(pool.target)
            for index, call in enumerate(calls):
                if layout is None:
                    task = spec['tasks'][index]
                    input_views, output_views = task['inputs'], task['destinations']
                else:
                    input_views, output_views = layout.pointers[index]
                if len(call.inputs) != len(input_views) or len(call.outputs) != len(output_views):
                    raise ValueError('grid template pointers differ from prepared calls')
                if layout is None:
                    inputs = (_GridPointer * len(call.inputs))(*(pointer(v) for v in input_views))
                    outputs = (_GridPointer * len(call.outputs))(*(pointer(v) for v in output_views))
                else:
                    inputs = (_GridPointer * len(call.inputs))(*(
                        (step, axis if reuse or axis != -2 else -1) for step, axis in input_views))
                    outputs = (_GridPointer * len(call.outputs))(*(
                        (step, axis if reuse or axis != -2 else -1) for step, axis in output_views))
                edges = [e.source for e in dependencies.edges if e.target == index]
                parents = (ctypes.c_uint64 * len(edges))(*edges)
                retained.extend((inputs, outputs, parents))
                stages.append(_GridStage(_Task(ctypes.cast(call.executable._call, ctypes.c_void_p),
                    call._inputs, call._outputs, call._strides, call.workspace.ctypes.data),
                    inputs, len(inputs), outputs, len(outputs), program_stride, parents, len(parents)))
            descriptors = (_GridStage * len(stages))(*stages)
            self._graph = _NativeGrid(pool, descriptors, compiled.grid,
                slots=min(math.prod(compiled.grid), len(pool.cpus)) if reuse else None)
            if (compiled.core.schedule is not None and math.prod(compiled.grid) > len(pool.cpus)
                    and hasattr(pool._handle, 'aks_grid_set_partition')
                    and callable(getattr(getattr(compiled.function, 'compiler', None), '_build_artifact', None))
                    and compiled.core.executable is calls[0].executable):
                from .worker_range import compile_worker
                cache = getattr(compiled.core, '_pool_partition', None)
                if cache is None or cache[0] != compiled.grid:
                    library, record, _ = compile_worker(compiled, managed=True)
                    cache = compiled.grid, ctypes.CDLL(str(library)), record['library_sha256']
                    object.__setattr__(compiled.core, '_pool_partition', cache)
                _, self._graph.partition_library, self._graph.partition_sha256 = cache
                fn = self._graph.partition_library.armkit_run_grid_partition
                setter = pool._handle.aks_grid_set_partition
                setter.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
                status = setter(self._graph._pointer, ctypes.cast(fn, ctypes.c_void_p))
                if status:
                    raise PoolError(status)
            # Freeze the wiring actually submitted, including binding-dependent
            # hazards and bounded workspace reuse. Never identify a composed
            # launch from its primary numerical library alone.
            if layout is not None:
                slots = min(math.prod(compiled.grid), len(pool.cpus)) if reuse else None
                self._execution_identity_template = launch_identity(compiled, layout, dependencies, slots)
            elif compiled.core.schedule is None:
                template = {k: v for k, v in spec.items()
                            if k not in ('owner', 'policy', 'pool', 'run', 'tasks', 'parents')}
                template['tasks'] = [dict({k: v for k, v in task.items() if k != 'function'}, stage=i)
                                     for i, task in enumerate(spec['tasks'])]
                template['parents'] = [[e.source for e in dependencies.edges if e.target == i]
                                       for i in range(len(calls))]
                template['workspace_slots'] = min(math.prod(compiled.grid), len(pool.cpus)) if reuse else None
                self._execution_identity_template = json.dumps(template, sort_keys=True, allow_nan=False)
            self.task_count = math.prod(compiled.grid) * len(calls)
            self._pool, self._calls, self._unique_calls = pool, calls, calls
            self._outputs = tuple(call.outputs for call in calls)
            self._executables = tuple({id(c.executable): c.executable for c in calls}.values())
            buffers = {id(a): (a, signature) for c in calls
                       for a, signature in zip(c._buffers, c._signatures)}
            self._buffers = tuple(pair[0] for pair in buffers.values())
            self._signatures = tuple(pair[1] for pair in buffers.values())
            self._buffer_checks, self._metadata_guard = 'python', None
            self._dispatch_kind, self._native_dispatch, self._native_replay = 'ctypes', None, None
            self._lock = threading.Lock()
            self._claim_locks = (self._lock, *(call._lock for call in calls))

    def _retain_buffer_metadata(self, arrays):
        from .runtime import native_checks_available
        super()._retain_buffer_metadata(arrays)
        context = self.pool.binding_context
        if getattr(context, 'cache', None) is None or not native_checks_available():
            return
        from .buffer_guard import prepare_native_graph_dispatch, prepare_native_guard, prepare_native_replay
        with self.pool._borrow(), self._claim_all():
            guard = prepare_native_guard(context, self._buffers)
            dispatch = prepare_native_graph_dispatch(context, self.pool, self._graph, self._calls)
            replay = prepare_native_replay(context)
            self._validate_metadata()
            self._metadata_guard, self._native_dispatch, self._native_replay = guard, dispatch, replay
            self._buffer_checks = self._dispatch_kind = 'native'

    def _dispatch(self, policy, result):
        return self.pool._handle.aks_pool_run_graph(self.pool._pointer, self._graph._pointer, ctypes.byref(result))
