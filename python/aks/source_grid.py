"""Source grid launches over shared compilation and native task descriptors."""

from contextlib import ExitStack
from dataclasses import dataclass, replace
import math
import os
from types import MappingProxyType

import numpy as np

from .grid_context import grid_scope, validate_grid
from .grid_memory import prove_grid_shape, validate_grid_calls
from .jit import PreparedFunction, _with_owner, _is_torch_tensor, _is_dlpack
from .pool import PreparedBatch


class _GridBatch(PreparedBatch):
    _validate_calls = staticmethod(validate_grid_calls)


@dataclass(frozen=True)
class GridTensorMetadata:
    """Array metadata visible to launch-grid callbacks; never tensor contents."""
    shape: tuple
    dtype: object

    @property
    def ndim(self): return len(self.shape)

    @property
    def size(self): return math.prod(self.shape)


def _grid_metadata(schema):
    from .function_bundle import _value
    from .jit import _NUMPY_TYPES
    from .types import DType

    def decode(spec):
        if spec[0] in ('tensor', 'buffer'):
            return GridTensorMetadata(tuple(spec[2]), DType(_NUMPY_TYPES[spec[1]]))
        if spec[0] in ('tuple', 'list'):
            return tuple(decode(child) for child in spec[1])
        return _value(spec)

    return MappingProxyType({name: decode(spec) for name, spec in schema})


class _GridLaunch:
    def __init__(self, batch, outputs, buffers, reads, writes):
        from .runtime import PreparedCall
        self.batch, self.outputs, self.buffers = batch, outputs, buffers
        self.reads, self.writes = tuple(reads), tuple(writes)
        self.signatures = tuple(PreparedCall._signature(a) for a in buffers)

    def _validate(self):
        if self.batch is not None: self.batch._validate_metadata()
        else:
            from .runtime import PreparedCall
            if self.signatures != tuple(PreparedCall._signature(a) for a in self.buffers):
                raise ValueError('prepared-grid buffer metadata changed; prepare a new grid')

    def __call__(self):
        if self.batch is not None: self.batch()
        else: self._validate()
        return self.outputs


class PreparedGrid(PreparedFunction):
    def _export(self, destination):
        from .function_bundle import export_function
        return export_function(self.compiled, destination, prepared=self)


def _output_leaves(value, schema):
    if schema is None:
        if type(value) is not np.ndarray and not _is_torch_tensor(value) and not _is_dlpack(value):
            raise TypeError('grid outputs require NumPy arrays, PyTorch tensors or CPU DLPack producers')
        return [value]
    tag, children = schema
    if type(value).__name__ != tag or len(value) != len(children):
        raise ValueError('caller outputs must match the function return structure')
    return [leaf for item, child in zip(value, children) for leaf in _output_leaves(item, child)]


@dataclass(frozen=True)
class GridArtifact:
    """Unloaded per-program code and an execution-host pool runtime."""
    function: object
    core: object
    grid: tuple
    pool_library: object
    pool_sha256: str | None
    _workers: int = 1
    _shared: object = None
    _resident_products: bool = False

    @property
    def kernel(self): return self.core.kernel

    @_with_owner
    def export_worker(self, destination):
        from .worker_range import export_worker
        return export_worker(self, destination)

    @property
    def workspace_bytes(self):
        from .grid_budget import GridStorage, workspace_bytes
        return workspace_bytes(self, GridStorage(True, self._workers, True))

    @_with_owner
    def export(self, destination, *, workers=None):
        workers = self._workers if workers is None else workers
        if type(workers) is not int or not 1 <= workers <= 2**31 - 1:
            raise ValueError('grid worker budget must be a positive INT32 integer')
        if self.function.resources is not None and workers != self._workers:
            raise ValueError('grid worker budget differs from compiled execution resources')
        from .function_bundle import export_function
        return export_function(replace(self, _workers=workers), destination)


@dataclass(frozen=True)
class CompiledGrid:
    function: object
    core: object
    grid: tuple
    max_internal_bytes: int | None = None
    _workers: int | None = None
    _shared: object = None
    _resident_products: bool = False

    def __post_init__(self):
        if self._workers is not None and (type(self._workers) is not int or self._workers < 1):
            raise ValueError('grid worker budget must be a positive integer')

    def _get_pool(self):
        workers = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
        pool = self.function._get_pool(self._workers or min(math.prod(self.grid), workers))
        if self._workers is None or self._workers == len(pool.cpus): return pool
        return pool._worker_view(self._workers)

    @property
    def kernel(self): return self.core.kernel

    @_with_owner
    def export_worker(self, destination):
        from .worker_range import export_worker
        return export_worker(self, destination)

    @property
    def logical_tiles(self):
        """Selected source tile dimensions, before any proven grid aggregation."""
        from .logical_tiles import Tile
        specs = self.function.definition.signature.parameters
        return MappingProxyType({name:value[1] for name,value in self.core.argument_schema
                                 if isinstance(specs[name].default, Tile)})

    @property
    def input_names(self):
        return tuple(name for name in self.core.input_names if not name.startswith('_aks_grid_id_'))

    @property
    def workspace_bytes(self):
        from .grid_budget import workspace_bytes
        return workspace_bytes(self)

    @property
    def memory_estimate(self):
        """Full-grid buffers plus a conservative runtime-bookkeeping reserve.

        This is not process RSS: compiler state, thread stacks and allocator
        overhead are excluded. Caller-provided outputs can reduce preparation's
        charge; the reported estimate assumes automatic output allocation.
        """
        from .grid_budget import estimate_grid
        return estimate_grid(self)

    def _check_budget(self, *, outputs=None, storage=None):
        if self.max_internal_bytes is None: return
        from .grid_budget import estimate_grid
        estimate = estimate_grid(self, outputs=outputs, storage=storage)
        if estimate.total_bytes > self.max_internal_bytes:
            raise ValueError(f'grid exceeds internal memory budget: required={estimate.total_bytes}, '
                f'limit={self.max_internal_bytes}, workspace={estimate.workspace_bytes}, '
                f'outputs={estimate.output_bytes}, bookkeeping={estimate.bookkeeping_bytes} '
                f'({estimate.storage})')

    @_with_owner
    def prepare(self, *args, outputs=None, workspace=None, **kwargs):
        from .logical_tiles import bind_specialization
        _, arrays, schema = bind_specialization(self.function, args, kwargs, self.core.argument_schema)
        return self._prepare_bound(arrays, schema, outputs=outputs, workspace=workspace)

    def _prepare_bound(self, arrays, schema, *, outputs=None, workspace=None):
        if schema != self.core.argument_schema:
            raise ValueError('JIT argument types, shapes or static values changed; compile a new specialization')
        leaves = None if outputs is None else tuple(_output_leaves(outputs, self.core.output_schema))
        self._check_budget(outputs=leaves)
        values = (*arrays.values(), *(leaves or ()), workspace)
        if any(_is_torch_tensor(a) for a in values):
            from .grid_frameworks import prepare_torch_grid
            call = prepare_torch_grid(self, arrays, leaves, workspace)
        elif any(_is_dlpack(a) for a in values):
            from .grid_frameworks import prepare_dlpack_grid
            call = prepare_dlpack_grid(self, arrays, leaves, workspace)
        else:
            call = self._prepare_numpy(arrays, outputs=leaves, workspace=workspace)
        return PreparedGrid(call, self.core.output_schema, compiled=self)

    def _prepare_numpy(self, arrays, *, outputs=None, workspace=None):
        self._check_budget(outputs=outputs)
        if any(type(a) is not np.ndarray for a in arrays.values()):
            raise TypeError('grid native inputs must be plain NumPy views')
        count = math.prod(self.grid)
        prove_grid_shape(self.kernel, self.grid)
        # Validate caller roots even for zero-sized grids, before taking slices.
        ordinary = {name: a for name, a in arrays.items() if name in self.core.input_names}
        placeholders = {f'_aks_grid_id_{axis}': np.asarray(0, dtype='i4') for axis in range(len(self.grid))}
        bindings = {n.attr('name'): (ordinary | placeholders)[n.attr('name')] for n in self.kernel.inputs}
        self.kernel.input_bindings(bindings)
        from .source_memory import validate_bindings
        validate_bindings(self.kernel, bindings)
        pool, compact = None, False
        if count:
            pool = self._get_pool()
            from .grid_budget import pool_storage
            self._check_budget(outputs=outputs, storage=pool_storage(pool))
            compact = hasattr(pool._handle, 'aks_grid_create')
        nodes = self.kernel.outputs
        keys = nodes if self.core.schedule is None else tuple(range(len(nodes)))
        if outputs is None:
            from .grid_outputs import allocate_outputs
            leaves = allocate_outputs(self)
        else:
            leaves = outputs
        if len(leaves) != len(nodes) or any(type(a) is not np.ndarray for a in leaves):
            raise ValueError('one NumPy output view is required per grid result')
        for a, node in zip(leaves, nodes):
            if (a.shape != self.grid + node.shape or a.dtype != np.dtype(node.dtype.numpy_name)
                    or not a.flags.writeable or not a.flags.aligned or not a.flags.c_contiguous):
                raise ValueError('grid outputs must be writable aligned contiguous arrays with grid-prefixed shapes')
        stride, size = (self.core.workspace_bytes + 63) // 64 * 64, self.workspace_bytes
        workspace = np.empty(size, dtype='u1') if workspace is None else workspace
        if (type(workspace) is not np.ndarray or workspace.dtype.hasobject or not workspace.flags.writeable
                or not workspace.flags.c_contiguous or not workspace.flags.aligned
                or workspace.ctypes.data % (8 if self.core.schedule is None else 4) or workspace.nbytes < size):
            raise ValueError('grid workspace must be writable, contiguous, correctly aligned and large enough')
        tensors = (*ordinary.values(), *leaves)
        if any(np.shares_memory(workspace, a) for a in tensors):
            raise ValueError('grid workspace must not overlap inputs or outputs')
        from .shared_memory import _root_key
        roots = {}
        for key, a in zip(keys, leaves):
            if key in roots and _root_key(roots[key]) != _root_key(a):
                raise ValueError('repeated grid results require the same output view')
            if (any(np.shares_memory(a, b) for b in ordinary.values()) or
                    any(np.shares_memory(a, b) for other, b in roots.items() if other != key)):
                raise ValueError('grid outputs must not overlap inputs or each other')
            roots[key] = a
        storage = workspace.reshape(-1).view('u1')
        if self._shared is not None:
            from .grid_shared_launch import PreparedSharedGrid
            batch = PreparedSharedGrid(self, pool, ordinary, leaves, storage)
            batch._retain_buffer_metadata((*arrays.values(), *leaves, workspace))
            from .access import input_accesses
            access = input_accesses(self.kernel)
            reads = tuple(arrays[r.name] for r in access if r.read and r.name in arrays)
            writes = (*tuple(arrays[r.name] for r in access if r.write and r.name in arrays), *leaves, workspace)
            return _GridLaunch(batch, tuple(leaves), (*arrays.values(), *leaves, workspace), reads, writes)
        flat = [a.reshape((count,) + n.shape) for a, n in zip(leaves, nodes)]
        # Old exported pools retain their original per-program preparation path.
        positions = ((0,) * len(self.grid),) if compact else np.ndindex(self.grid)
        calls, programs = [], []
        for task, position in enumerate(positions):
            ids = {f'_aks_grid_id_{axis}': np.frombuffer(np.int32(index).tobytes(), dtype='i4').reshape(())
                   for axis, index in enumerate(position)}
            offset = task * stride
            bindings = ordinary | ids
            inputs = {n.attr('name'): bindings[n.attr('name')] for n in self.kernel.inputs}
            # A one-element slice preserves storage identity for scalar results.
            out_views = {key: a[task:task + 1].reshape(n.shape) for key, a, n in zip(keys, flat, nodes)}
            out = tuple(out_views[key] for key in keys)
            scratch = storage[offset:offset + self.core.workspace_bytes]
            if self.core.schedule is None:
                programs.append(self.core.executable.prepare_program(inputs, out, scratch))
            else:
                calls.append(self.core.executable.prepare(**inputs, outputs=out, workspace=scratch))
        batch = None
        if count:
            if compact:
                from .grid_launch import PreparedCompactGrid
                batch = PreparedCompactGrid(pool, self, programs[0] if programs else calls)
            elif self.core.schedule is None:
                from .grid_composition import prepare_grid_graph
                executable = self.core.executable
                batch = prepare_grid_graph(pool, programs, executable.plan.dependencies,
                    preparation_dependencies=(None if executable._preparation is None else
                                              executable.execution_dependencies()))
            else:
                batch = _GridBatch(pool, calls)
            batch._retain_buffer_metadata((*arrays.values(), *leaves, workspace))
        retained = (*arrays.values(), *leaves, workspace)
        from .access import input_accesses
        accesses = input_accesses(self.kernel)
        reads = tuple(arrays[r.name] for r in accesses if r.read and r.name in arrays) if count else ()
        writes = (*tuple(arrays[r.name] for r in accesses if r.write and r.name in arrays),
                  *leaves, workspace) if count else ()
        return _GridLaunch(batch, tuple(leaves), retained, reads, writes)

    def __call__(self, *args, **kwargs):
        with self.prepare(*args, **kwargs) as call: return call()

    @_with_owner
    def export(self, destination):
        from .function_bundle import export_function
        return export_function(self, destination)

    def get_kernel_source(self):
        if self._shared is not None:
            suffix = 'kernel.ll' if self.core.backend == 'llvm' else 'kernel.c'
            paths = dict.fromkeys(binary.library.with_name(suffix) for binary in self._shared.binaries)
            return '\n\n'.join(path.read_text(encoding='utf-8') for path in paths)
        return self.core.get_kernel_source()

    @_with_owner
    def register_torch(self, name, **options):
        from .grid_torch import register_grid
        return register_grid(name, self, **options)


@dataclass(frozen=True)
class GridFunction:
    function: object
    grid: object

    def __post_init__(self):
        if not callable(self.grid):
            object.__setattr__(self, 'grid', validate_grid(self.grid))

    def _resolve(self, schema):
        return validate_grid(self.grid(_grid_metadata(schema))) if callable(self.grid) else self.grid

    def _bind_for_grid(self, args, kwargs, *, artifact=False, build=None):
        binder=self.function._bind_artifact if artifact else self.function._bind_for_compile
        if not artifact and self.function.resources is None:
            from .logical_tiles import bind_execution_domain
            bind_execution_domain(self.function)
        bound,arrays,schema=binder(args,kwargs)
        from .logical_tile_selection import select_binding
        bound,schema=select_binding(self,args,kwargs,bound,schema,build=build)
        return bound,arrays,schema

    def _compile(self, bound, schema, *, planning_budget=None, _program_grouping="auto"):
        if self.function.schedule is not None and self.function.schedule.threads != 1:
            raise ValueError('grid programs use serial per-program schedules; parallelism comes from the launch grid')
        if _program_grouping not in ("auto", "original"):
            raise ValueError("unknown program grouping")
        policy = self.function.policy
        if _program_grouping == "original" and (self.function.schedule is not None or
                (policy is not None and policy.reuse != "auto")):
            raise ValueError("structural candidates require automatic scheduling")
        grid = self._resolve(schema)
        resident_products = False
        with grid_scope(grid):
            from .grid_grouping import compile_grouped
            grouped = (None if _program_grouping == "original" else
                       compile_grouped(self.function, bound, schema, grid, planning_budget=planning_budget))
            if grouped is None:
                core = self.function._compile_bound(bound, schema, task_grid=True)
            else:
                core, grid, _, resident_products = grouped
        from .grid_shared_compile import select_shared_grid
        resources = self.function.resources
        return select_shared_grid(CompiledGrid(self.function, core, grid,
            max_internal_bytes=None if planning_budget is None else planning_budget.total_bytes,
            _workers=resources.workers if resources is not None else None,
            _resident_products=resident_products), planning_budget=planning_budget)

    @_with_owner
    def compile(self, *args, **kwargs):
        with ExitStack() as build:
            bound, _, schema = self._bind_for_grid(args, kwargs, build=build)
            return self._compile(bound, schema)

    @_with_owner
    def compile_artifact(self, *args, **kwargs):
        """Compile a launch grid from metadata without loading or starting workers."""
        with ExitStack() as build:
            return self._build_artifact(args, kwargs, build)

    @_with_owner
    def _compile_host_artifact(self, arguments):
        with ExitStack() as build:
            return self._numerical_artifact((), arguments, build)

    @_with_owner
    def export_worker(self, destination, /, *args, **kwargs):
        """Compile and export a native worker for a caller-owned thread team."""
        with ExitStack() as build:
            artifact = self._numerical_artifact(args, kwargs, build)
            return artifact.export_worker(destination)

    def _build_artifact(self, args, kwargs, build):
        from pathlib import Path
        from .bundle import _elf
        from .pool import build_pool_library
        from .runtime import file_hash
        artifact = self._numerical_artifact(args, kwargs, build)
        if not math.prod(artifact.grid):
            return artifact
        library = Path(build_pool_library(self.function.compiler))
        core = artifact.core
        child = core.executable if core.schedule is not None else core.executable.children[0]
        if _elf(library) != _elf(child.library):
            raise ValueError('grid and pool libraries require different platforms')
        return replace(artifact, pool_library=library, pool_sha256=file_hash(library))

    def _numerical_artifact(self, args, kwargs, build):
        if self.function.schedule is not None and self.function.schedule.threads != 1:
            raise ValueError('grid programs use serial per-program schedules; parallelism comes from the launch grid')
        bound, _, schema = self._bind_for_grid(args, kwargs, artifact=True, build=build)
        grid = self._resolve(schema)
        resident_products = False
        with grid_scope(grid):
            from .grid_grouping import compile_grouped
            grouped = compile_grouped(self.function, bound, schema, grid, artifact=True)
            if grouped is None:
                core = self.function._compile_artifact_bound(bound, schema, task_grid=True)
            else:
                core, grid, _, resident_products = grouped
        resources = self.function.resources
        artifact = GridArtifact(self.function, core, grid, None, None,
                                _workers=resources.workers if resources is not None else 1,
                                _resident_products=resident_products)
        from .grid_shared_compile import select_shared_artifact
        return select_shared_artifact(artifact)

    @_with_owner
    def tune(self, *args, reference, rtol, atol, environment, configurations=None,
             input_reference=None, outputs=None, workspace=None, database=None,
             tuning=None, **kwargs):
        """Measure complete launches, retaining the selected source specialization."""
        from .logical_grid_tuning import handles, tune_logical_grid
        if handles(self,args,kwargs,configurations):
            return tune_logical_grid(self,args,kwargs,reference=reference,rtol=rtol,atol=atol,
                environment=environment,configurations=configurations,input_reference=input_reference,
                outputs=outputs,workspace=workspace,database=database,tuning=tuning)
        from .grid_tuning import tune_grid
        return tune_grid(self, args, kwargs, reference=reference, rtol=rtol, atol=atol,
            environment=environment, configurations=configurations,
            input_reference=input_reference, outputs=outputs, workspace=workspace,
            database=database, tuning=tuning)

    @_with_owner
    def tune_isolated(self, *args, directory, reference, rtol, atol, environment,
                      configurations=None, input_reference=None, outputs=None,
                      workspace=None, cpus=None, max_seconds=300, tuning=None, **kwargs):
        """Tune a frozen grid in a bounded Linux worker, without caller writes."""
        from .isolated_grid import tune_grid_isolated
        return tune_grid_isolated(self, args, kwargs, directory=directory, reference=reference,
            rtol=rtol, atol=atol, environment=environment, configurations=configurations,
            input_reference=input_reference, outputs=outputs, workspace=workspace,
            cpus=cpus, max_seconds=max_seconds, tuning=tuning)

    @_with_owner
    def prepare(self, *args, outputs=None, workspace=None, **kwargs):
        with ExitStack() as build:
            bound, arrays, schema = self._bind_for_grid(args, kwargs, build=build)
            executable = self._compile(bound, schema)
        return executable._prepare_bound(arrays, schema, outputs=outputs, workspace=workspace)

    @_with_owner
    def __call__(self, *args, outputs=None, workspace=None, **kwargs):
        with ExitStack() as build:
            bound, arrays, schema = self._bind_for_grid(args, kwargs, build=build)
            compiled = self._compile(bound, schema)
        if workspace is None and compiled.core.output_schema in (None, ('none', ())):
            from .hot_binding import replay, MISS
            result = replay(self.function, compiled, arrays, schema, outputs, grid=True)
            if result is not MISS:
                return result
        with compiled._prepare_bound(arrays, schema, outputs=outputs, workspace=workspace) as call:
            return call()
