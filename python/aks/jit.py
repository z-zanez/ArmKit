"""Source-function specialization over the existing compiler and native ABI."""

from collections import OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import wraps
import inspect
import os
import sys
import threading

import numpy as np

from .frontend import KernelDefinition, _restore, _validate_argument
from .ir import Tensor, input_tensor
from .schedule import Schedule
from .types import DType, TensorType
from .compiler_pipeline import plan_source as _plan_source


_NUMPY_TYPES = dict(bool='bool', int8='i8', uint8='u8', int32='i32', float16='f16',
                    bfloat16='bf16', float32='f32', float64='f64')
_NUMPY_DESCRIPTORS = {np.dtype(name): (name, code)
                      for name, code in _NUMPY_TYPES.items() if name != 'bfloat16'}
_DEFER_TRACE_INPUTS = object()


def _explain_compiled_handle(handle):
    from .compiled_report import describe
    return describe(handle)


def _numpy_descriptor(dtype):
    descriptor = _NUMPY_DESCRIPTORS.get(dtype)
    if descriptor is not None:
        return descriptor
    # Optional extension dtypes remain lazy; unsupported/endian checks stay live.
    name = dtype.name
    return name, _NUMPY_TYPES.get(name)


@dataclass
class _DeferredBinding:
    signature: object
    arguments: dict
    schema: tuple

    def materialize(self):
        from .source_memory import buffer_input
        index = 0
        def restore(value, spec):
            nonlocal index
            tag = spec[0]
            if tag in ('tensor', 'buffer'):
                name = '_aks_arg_' + str(index)
                index += 1
                constructor = buffer_input if tag == 'buffer' else input_tensor
                return constructor(name, spec[2], _NUMPY_TYPES[spec[1]])
            if tag in ('tuple', 'list'):
                return type(value)(restore(item, child) for item, child in zip(value, spec[1]))
            return value
        return inspect.BoundArguments(self.signature,
            {name: restore(self.arguments[name], spec) for name, spec in self.schema})


def _is_torch_tensor(value):
    module = sys.modules.get('torch')
    return module is not None and isinstance(value, module.Tensor)


def _is_dlpack(value):
    return not isinstance(value, np.ndarray) and not _is_torch_tensor(value) and \
        callable(getattr(value, '__dlpack__', None)) and callable(getattr(value, '__dlpack_device__', None))


def _owner_scope(function, *, allow_closed=False):
    borrow = getattr(function, '_borrow', None)
    return nullcontext() if borrow is None else borrow(allow_closed=allow_closed)


def _with_owner(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with _owner_scope(self.function):
            return method(self, *args, **kwargs)
    return guarded


@dataclass
class _CallState:
    closed: bool = False
    lock: object = field(default_factory=threading.RLock)


@dataclass(frozen=True)
class PreparedFunction:
    """Retains the native call and restores the source function's output tree."""
    native_call: object
    schema: object
    program_bindings: tuple = field(default=(), repr=False, compare=False)
    compiled: object = field(default=None, repr=False, compare=False)
    _pid: int = field(default_factory=os.getpid, repr=False, compare=False)
    _state: object = field(default_factory=_CallState, repr=False, compare=False)

    @contextmanager
    def _borrow(self, *, allow_closed=False):
        if os.getpid() != self._pid:
            raise RuntimeError('prepared JIT call inherited across fork; prepare again in the child process')
        owner = self.compiled.function if self.compiled is not None else None
        with _owner_scope(owner, allow_closed=allow_closed), self._state.lock:
            if self._state.closed and not allow_closed: raise RuntimeError('prepared JIT call is closed')
            yield

    @property
    def outputs(self):
        with self._borrow(): return _restore(self.schema, iter(self.native_call.outputs))

    def __call__(self):
        with self._borrow(): return _restore(self.schema, iter(self.native_call()))

    def export(self, destination):
        """Export native artifacts and the source calling convention."""
        with self._borrow(): return self._export(destination)

    def _export(self, destination):
        if self.compiled is not None:
            from .function_bundle import export_function
            return export_function(self.compiled, destination, prepared=self)
        if not self.program_bindings:
            raise ValueError('use compiled.export() for a single-kernel specialization')
        from .program_bundle import export_program
        return export_program(self.native_call.graph, destination, bindings=dict(self.program_bindings))

    def close(self):
        with self._borrow(allow_closed=True):
            if not self._state.closed:
                close = getattr(self.native_call, 'close', None)
                if close is not None: close()
                self._state.closed = True
                object.__setattr__(self, 'native_call', None)
                object.__setattr__(self, 'program_bindings', ())
                object.__setattr__(self, 'compiled', None)

    def __enter__(self):
        with self._borrow(): return self

    def __exit__(self, *_): self.close()


@dataclass(frozen=True)
class FunctionArtifact:
    """An unloaded specialization retaining source argument and return schemas."""
    function: object
    executable: object
    argument_schema: tuple
    output_schema: object
    schedule: Schedule | None
    backend: str

    @property
    def kernel(self):
        return self.executable.plan.kernel if self.schedule is None else self.executable.kernel

    @property
    def workspace_bytes(self): return self.executable.workspace_bytes

    @property
    def stage_schedules(self):
        return tuple(s.schedule for s in self.executable.plan.stages) if self.schedule is None else (self.schedule,)

    @_with_owner
    def explain(self):
        """Describe the selected lowering without compiling or executing it."""
        return _explain_compiled_handle(self)

    @_with_owner
    def export(self, destination):
        from .function_bundle import export_function
        return export_function(self, destination)


@dataclass(frozen=True)
class CompiledFunction:
    function: object
    executable: object
    argument_schema: tuple
    output_schema: object
    schedule: Schedule | None
    backend: str

    @property
    def kernel(self):
        return self.executable.plan.kernel if self.schedule is None else self.executable.kernel

    @property
    def stage_schedules(self):
        """A single schedule or the schedules of a compiler-partitioned program."""
        if self.schedule is None: return tuple(s.schedule for s in self.executable.plan.stages)
        from .plan_choice import ChoiceExecutable
        if type(self.executable) is ChoiceExecutable:
            return tuple(branch.schedule if self.executable.pool is not None else
                         Schedule(**branch.metadata['metadata']['schedule'])
                         for branch in self.executable.branches)
        return (self.schedule,)

    @property
    def workspace_bytes(self): return self.executable.workspace_bytes

    @property
    def input_names(self):
        """Native input order for framework registration and bundle consumers."""
        return tuple(n.attr('name') for n in self.kernel.inputs)

    @_with_owner
    def explain(self):
        """Describe the selected lowering without changing the execution path."""
        return _explain_compiled_handle(self)

    @_with_owner
    def export(self, destination):
        """Export the specialization with its original function signature."""
        if self.schedule is None:
            raise ValueError('composed programs require compiled.prepare(...).export(destination)')
        from .function_bundle import export_function
        return export_function(self, destination)

    @_with_owner
    def register_torch(self, name, **options):
        """Register the specialization with PyTorch's flat Tensor[] contract."""
        if os.getpid() != self.function._pid:
            raise RuntimeError('JIT function inherited across fork; create a new function in the child process')
        from .torch import register_executable
        operator = register_executable(name, self.executable, **options)
        operator._source_owner = self.function
        return operator

    @_with_owner
    def prepare(self, *args, outputs=None, workspace=None, **kwargs):
        return self._prepare_arguments(args, kwargs, outputs, workspace, retained=True)

    def _prepare_arguments(self, args, kwargs, outputs, workspace, *, retained):
        from .logical_tiles import bind_specialization
        _, arrays, schema = bind_specialization(self.function, args, kwargs, self.argument_schema)
        return self._prepare_bound(arrays, schema, outputs=outputs, workspace=workspace, retained=retained)

    def _prepare_bound(self, arrays, schema, *, outputs=None, workspace=None, retained=False):
        if schema != self.argument_schema:
            raise ValueError('JIT argument types, shapes or static values changed; compile a new specialization')
        inputs = {n.attr('name'): arrays[n.attr('name')] for n in self.kernel.inputs}
        prepare = (self.executable.prepare_launch
                   if self.schedule is not None and self.schedule.threads > 1 else self.executable.prepare)
        if outputs is not None:
            values = []
            def flatten(value, structure):
                if structure is None:
                    if not isinstance(value, np.ndarray) and not _is_torch_tensor(value) and not _is_dlpack(value):
                        raise TypeError('output leaves must be arrays, PyTorch tensors or CPU DLPack producers')
                    values.append(value)
                else:
                    tag, children = structure
                    if type(value).__name__ != tag or len(value) != len(children):
                        raise ValueError('caller outputs must match the function return structure')
                    for item, child in zip(value, children): flatten(item, child)
            flatten(outputs, self.output_schema)
            outputs = tuple(values)
        if any(_is_torch_tensor(a) for a in (*arrays.values(), *(outputs or ()))):
            from .torch_jit import prepare_torch
            return prepare_torch(self, inputs, outputs, workspace)
        if any(_is_dlpack(a) for a in (*arrays.values(), *(outputs or ()), workspace)):
            from .dlpack_jit import prepare_dlpack
            return prepare_dlpack(self, inputs, outputs, workspace)
        options = {}
        if retained and (self.schedule is None or self.schedule.threads > 1):
            from .runtime import native_checks_available
            if (all(type(a) is np.ndarray for a in (*inputs.values(), *(outputs or ())))
                    and (workspace is None or type(workspace) is np.ndarray)
                    and getattr(getattr(self.function, 'pool', None), 'compiler', None) is not None
                    and native_checks_available()):
                options = dict(buffer_checks='native', dispatch='native')
        call = prepare(**inputs, outputs=outputs, workspace=workspace, **options)
        if retained:
            from .runtime import _automatic_native_prepared
            call = _automatic_native_prepared(call, getattr(self.function, 'compiler', None))
            if (workspace is None and self.schedule is not None and self.schedule.matrix_engine == 'sme'
                    and self.schedule.threads == 1 and getattr(call, '_native_dispatch', None) is not None):
                from .sme_converted_panel import bind_retained
                bind_retained(call, self.function.compiler, self.schedule)
        bindings = ()
        if self.schedule is None:
            bindings = tuple(inputs.items()) + tuple(('_aks_output_'+str(i), a) for i, a in enumerate(call.outputs))
        return PreparedFunction(call, self.output_schema, bindings, self)

    @_with_owner
    def __call__(self, *args, outputs=None, workspace=None, **kwargs):
        with self._prepare_arguments(args, kwargs, outputs, workspace, retained=False) as call:
            return call()

    def get_kernel_source(self):
        """Return the actual generated sources, including managed stages."""
        root = self.executable
        def leaves(executable):
            children = getattr(executable, 'artifact_children', getattr(executable, 'children', None))
            if children is None:
                yield executable
            else:
                for child in children: yield from leaves(child)
        paths = dict.fromkeys(child.library.parent / ('kernel.ll' if self.backend == 'llvm' else 'kernel.c')
                              for child in leaves(root))
        return '\n\n'.join(path.read_text(encoding='utf-8') for path in paths)


class JITFunction:
    """Array-to-native convenience entry; compile/prepare stay explicit options.

    Array values are runtime inputs. Python scalar/dtype arguments are static;
    pass a zero-dimensional array for a runtime scalar. Ordinary calls check
    current source dependencies. A compiled handle freezes its source trace.
    """

    def __init__(self, function, *, compiler=None, target=None, schedule=None, backend='llvm', pool=None, policy=None,
                 resources=None):
        self.definition = function if isinstance(function, KernelDefinition) else KernelDefinition(function)
        if {'outputs', 'workspace'} & set(self.definition.signature.parameters):
            raise ValueError('outputs and workspace are reserved JIT binding argument names')
        if backend not in ('llvm', 'c'): raise ValueError('backend must be llvm or c')
        if schedule is not None and not isinstance(schedule, Schedule): raise TypeError('schedule must be Schedule')
        from .block_policy import BlockPolicy
        if policy is not None and not isinstance(policy, BlockPolicy): raise TypeError('policy must be BlockPolicy')
        from .resources import ExecutionResources
        if resources is not None:
            if not isinstance(resources, ExecutionResources):
                raise TypeError('resources must be ExecutionResources')
            if target is not None and target != resources.target:
                raise ValueError('target differs from execution resources')
            if pool is not None and (pool.target != resources.target or len(pool.cpus) != resources.workers):
                raise ValueError('pool differs from execution resources')
            if schedule is not None and schedule.threads > resources.workers:
                raise ValueError('schedule exceeds execution worker budget')
            target = resources.target
            self._logical_tile_context = resources
        self.resources = resources
        self.policy = policy
        self.compiler, self.target, self.schedule, self.backend, self.pool = compiler, target, schedule, backend, pool
        self.__name__, self.__doc__ = self.definition.__name__, self.definition.__doc__
        self.__wrapped__ = self.definition.function
        self._pid = os.getpid()
        self._compiled, self._lock = OrderedDict(), threading.RLock()
        self._traces = OrderedDict()
        self._positional_binding = None
        self._grid_plans = OrderedDict()
        self._shared_grid_plans = OrderedDict()
        self._dlpack_runtime = None
        self._direct_panel_call = None
        self._hot_call = None
        self._hot_grid_call = None
        self._closed, self._owned_pool = False, False
        self._pool_key = id(pool)

    @contextmanager
    def _borrow(self, *, allow_closed=False):
        if os.getpid() != self._pid:
            raise RuntimeError('JIT function inherited across fork; create a new function in the child process')
        with self._lock:
            if self._closed and not allow_closed: raise RuntimeError('JIT function is closed')
            yield

    def _get_pool(self, workers):
        if self.pool is None:
            from .shared_pool import acquire
            self.pool = acquire(self.resources.workers if self.resources is not None else workers,
                                   compiler=self.compiler,
                                   **({'cpus': self._execution_cpus}
                                      if hasattr(self, '_execution_cpus') else {}))
            self._owned_pool = True
        return (self.pool._worker_view(workers) if self.resources is not None
                and workers != len(self.pool.cpus) else self.pool)

    def close(self):
        """Invalidate source handles and close only a lazily owned worker pool."""
        with self._borrow(allow_closed=True):
            if not self._closed:
                if self._hot_call is not None:
                    self._hot_call.close()
                    self._hot_call = None
                if self._hot_grid_call is not None:
                    self._hot_grid_call.close()
                    self._hot_grid_call = None
                if self._direct_panel_call is not None:
                    self._direct_panel_call[2].close()
                    self._direct_panel_call = None
                if self._owned_pool: self.pool.close()
                self._compiled.clear()
                self._traces.clear()
                self._grid_plans.clear()
                self._shared_grid_plans.clear()
                if hasattr(self, '_logical_choices'):
                    self._logical_choices.clear()
                self._closed = True

    def __enter__(self):
        with self._borrow(): return self

    def __exit__(self, *_): self.close()

    def __del__(self):
        if getattr(self, '_owned_pool', False) and os.getpid() == self._pid:
            try: self.close()
            except Exception: pass

    def _get_dlpack_runtime(self):
        if os.getpid() != self._pid: raise RuntimeError('DLPack JIT cannot be used after fork')
        with self._lock:
            if self._dlpack_runtime is None:
                from .runtime import Compiler
                from .dlpack import DLPackRuntime
                if self.compiler is None: self.compiler = Compiler()
                self._dlpack_runtime = DLPackRuntime(compiler=self.compiler)
            return self._dlpack_runtime

    def _adopt_dlpack_runtime(self, runtime):
        runtime._check_process()
        with self._lock:
            if self._dlpack_runtime is None: self._dlpack_runtime = runtime

    def _bind(self, args, kwargs, *, trace=True, type_specs=False, _bound=None):
        if os.getpid() != self._pid:
            raise RuntimeError('JIT function inherited across fork; create a new JIT function in the child process')
        bound = self.definition.signature.bind(*args, **kwargs) if _bound is None else _bound
        bound.apply_defaults()
        from .logical_tiles import resolve
        resolve(self, bound)
        build_inputs = trace and trace is not _DEFER_TRACE_INPUTS
        arrays = {}
        frameworks = set()
        imports = {}
        from .source_memory import buffer_input
        def convert(value, reference=False):
            constructor = buffer_input if reference else input_tensor
            tag = 'buffer' if reference else 'tensor'
            if type_specs and isinstance(value, TensorType):
                if any(type(d) is not int for d in value.shape):
                    raise ValueError('artifact arguments require concrete tensor shapes')
                name = '_aks_arg_' + str(len(arrays))
                arrays[name] = value
                dtype = next(name for name, code in _NUMPY_TYPES.items() if code == value.dtype.value)
                return constructor(name, value.shape, value.dtype), (tag, dtype, value.shape)
            if type_specs and (_is_dlpack(value) or _is_torch_tensor(value)):
                raise TypeError('offline framework inputs require TensorType specifications')
            if _is_dlpack(value):
                from .dlpack_jit import import_tensor
                if id(value) not in imports:
                    imports[id(value)] = import_tensor(self, value)
                tensor = imports[id(value)]
                array = tensor.numpy()
                dtype_name, dtype = _numpy_descriptor(array.dtype)
                if dtype is None or not array.dtype.isnative:
                    raise TypeError('unsupported JIT DLPack dtype: '+str(array.dtype))
                frameworks.add('dlpack')
                name = '_aks_arg_'+str(len(arrays))
                arrays[name] = tensor
                shape = array.shape
                return (constructor(name, shape, dtype) if build_inputs else None), (tag, dtype_name, shape)
            if isinstance(value, np.ndarray):
                frameworks.add('numpy')
                dtype_name, dtype = _numpy_descriptor(value.dtype)
                if dtype is None or not value.dtype.isnative:
                    raise TypeError('unsupported JIT array dtype: '+str(value.dtype))
                name = '_aks_arg_'+str(len(arrays))
                arrays[name] = value
                shape = value.shape
                return (constructor(name, shape, dtype) if build_inputs else None), (tag, dtype_name, shape)
            if _is_torch_tensor(value):
                from .torch_jit import tensor_spec
                frameworks.add('torch')
                shape, dtype = tensor_spec(value)
                name = '_aks_arg_'+str(len(arrays))
                arrays[name] = value
                return (constructor(name, shape, dtype) if build_inputs else None), (tag, np.dtype(dtype.numpy_name).name, shape)
            if type(value) in (tuple, list):
                parts = [convert(v, reference) for v in value]
                return (type(value)(v for v, _ in parts) if trace else None), (type(value).__name__, tuple(s for _, s in parts))
            if isinstance(value, Tensor): raise TypeError('JIT expects arrays; use @kernel to compose Tensor expressions')
            if reference: raise TypeError('Buffer parameters require arrays or containers of arrays')
            _validate_argument(value)
            key = value.hex() if type(value) is float else value.value if isinstance(value, DType) else value
            return value, (type(value).__name__, key)
        converted, schema = {}, []
        from .source_memory import is_buffer_annotation
        for name, value in bound.arguments.items():
            reference = is_buffer_annotation(self.definition.signature.parameters[name].annotation,
                                             getattr(self.definition, 'function', None))
            converted[name], item = convert(value, reference)
            schema.append((name, item))
        if 'torch' in frameworks and len(frameworks) > 1:
            raise TypeError('JIT inputs must not mix PyTorch with another array framework')
        # Compiled handles validate the same schema without building unused IR inputs.
        if trace is _DEFER_TRACE_INPUTS:
            return _DeferredBinding(self.definition.signature, converted, tuple(schema)), arrays, tuple(schema)
        return (inspect.BoundArguments(self.definition.signature, converted) if trace else None), arrays, tuple(schema)

    def _bind_for_compile(self, args, kwargs):
        if self.resources is None and (self.pool is not None or hasattr(os, 'sched_getaffinity')):
            from .logical_tiles import bind_execution_domain
            bind_execution_domain(self)
        if (getattr(self._bind, '__func__', None) is _DEFAULT_BIND
                and getattr(self._trace_bound, '__func__', None) is _DEFAULT_TRACE
                and getattr(self._compile_bound, '__func__', None) is _DEFAULT_COMPILE):
            if not kwargs and args and all(type(a) is np.ndarray for a in args):
                signature = self.definition.signature
                binding = self._positional_binding
                if binding is None or binding[0] is not signature:
                    parameters = signature.parameters.values()
                    names = tuple(signature.parameters) if all(
                        p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                        and p.default is p.empty and p.annotation is p.empty for p in parameters) else ()
                    binding = self._positional_binding = (signature, names,
                        tuple('_aks_arg_' + str(i) for i in range(len(names))))
                names, slots = binding[1:]
                if len(args) == len(names):
                    specs = [_NUMPY_DESCRIPTORS.get(a.dtype) for a in args]
                    if all(specs):
                        schema = tuple((name, ('tensor', spec[0], a.shape))
                                       for name, spec, a in zip(names, specs, args))
                        arrays = dict(zip(slots, args))
                        return _DeferredBinding(signature, dict.fromkeys(signature.parameters), schema), arrays, schema
            return self._bind(args, kwargs, trace=_DEFER_TRACE_INPUTS)
        return self._bind(args, kwargs)

    def compile(self, *args, **kwargs):
        with self._borrow():
            bound, _, schema = self._bind_for_compile(args, kwargs)
            return self._compile_bound(bound, schema)

    def compile_artifact(self, *args, **kwargs):
        """Compile from concrete TensorType/NumPy metadata without loading code."""
        with self._borrow():
            bound, _, schema = self._bind_artifact(args, kwargs)
            return self._compile_artifact_bound(bound, schema)

    def _bind_artifact(self, args, kwargs):
        if self.target is None:
            raise ValueError('source artifact compilation requires an explicit target')
        if self.pool is not None:
            raise ValueError('source artifact compilation does not use a live pool; configure a schedule instead')
        return self._bind(args, kwargs, type_specs=True)

    def _compile_artifact_bound(self, bound, schema, *, task_grid=False, traced=None, column_exports=False):
        from .runtime import Compiler
        from .compilation_reuse import compilation_scope
        if self.compiler is None: self.compiler = Compiler()
        kernel, output_schema = self._trace_bound(bound) if traced is None else traced
        from .resources import ExecutionResources
        resources = self.resources or ExecutionResources(self.target,
            self.schedule.threads if self.schedule is not None else 1)
        with compilation_scope(self.compiler, max_entries=8, lowering=True, resources=resources):
            schedule, composition = _plan_source(kernel, self.compiler, self.target,
                self.backend, self.schedule, task_grid=task_grid, allow_host_queries=False, policy=self.policy,
                column_exports=column_exports, resources=self.resources,
                workers=self.resources.workers if self.resources is not None and not task_grid else 1)
            if composition is not None:
                from .source_artifact import compile_composition
                executable = compile_composition(composition, self.compiler, runtime=not task_grid)
                schedule = None
            else:
                executable = self.compiler.compile(kernel, backend=self.backend,
                                                   schedule=schedule, target=self.target)
                if self.schedule is None and not task_grid and schedule.threads == 1:
                    from .layout_variants import with_layout_choice
                    executable = with_layout_choice(executable, compiler=self.compiler,
                        target=self.target, backend=self.backend)
        return FunctionArtifact(self, executable, schema, output_schema, schedule, self.backend)

    def _trace_bound(self, bound):
        return self.definition.trace_result(*bound.args, **bound.kwargs)

    def _trace_specialization(self, bound, schema):
        from .source_dependencies import dependency_key
        dependency = (dependency_key(self.definition, compiler=self.compiler)
                      if getattr(self._trace_bound, '__func__', None) is _DEFAULT_TRACE
                      and getattr(self._bind, '__func__', None) is _DEFAULT_BIND else None)
        trace_key = None if dependency is None else (schema, dependency, self.__name__)
        traced = None if trace_key is None else self._traces.get(trace_key)
        fresh_trace = traced is None
        if traced is None:
            if type(bound) is _DeferredBinding: bound = bound.materialize()
            kernel, output_schema = self._trace_bound(bound)
            # Provenance participates in source-handle identity, even when
            # helper replacement leaves the numerical graph unchanged.
            source_key = repr(kernel.source_map)
            traced = kernel, output_schema, source_key
        else:
            self._traces.move_to_end(trace_key)
            kernel, output_schema, source_key = traced
        return trace_key, traced, fresh_trace

    def _compile_bound(self, bound, schema, *, task_grid=False, traced=None, column_exports=False):
        if traced is None:
            trace_key, traced, fresh_trace = self._trace_specialization(bound, schema)
        else:
            trace_key, fresh_trace = None, False
            kernel, output_schema = traced
            traced = kernel, output_schema, repr(kernel.source_map)
        kernel, output_schema, source_key = traced
        with self._lock, ExitStack() as compilation:
            from .runtime import Compiler
            from .target import Target
            compiler = self.compiler
            if compiler is None:
                compiler = self.compiler = Compiler()
            target = self.target or (self.pool.target if self.pool is not None else Target.host())
            key = (kernel.digest, source_key, schema, output_schema, repr(target.to_dict()),
                   repr(compiler.identity), self.backend, self.schedule, self.policy, self._pool_key,
                   task_grid, column_exports, self.resources)
            if key in self._compiled:
                self._compiled.move_to_end(key)
                if fresh_trace: self._remember_trace(trace_key, traced)
                return self._compiled[key]
            from .compilation_reuse import compilation_scope
            compilation.enter_context(compilation_scope(compiler, max_entries=8, lowering=True,
                                                         resources=self.resources))
            schedule, composition = _plan_source(kernel, compiler, target, self.backend, self.schedule,
                workers=(1 if task_grid else self.resources.workers if self.resources is not None
                         else len(self.pool.cpus) if self.pool is not None else 1), task_grid=task_grid,
                policy=self.policy, column_exports=column_exports, allow_host_queries=self.resources is None,
                resources=self.resources, pool_context=self if self.pool is not None else None)
            previous_pool = self.pool
            try:
                if composition is not None:
                    if task_grid:
                        from .grid_composition import build_grid_composition
                        executable = build_grid_composition(composition, compiler)
                    else:
                        executable = composition.build(compiler, pool=self._get_pool(composition.estimate.workers),
                                                       workspace_limit=1 << 30)
                    schedule = None
                else:
                    executable = compiler.build(kernel, backend=self.backend, schedule=schedule, target=target,
                        **({'pool': self._get_pool(schedule.threads)} if schedule.threads > 1 else {}))
                    if self.schedule is None and not task_grid:
                        if schedule.threads == 1:
                            from .layout_variants import with_layout_choice
                            executable = with_layout_choice(executable, compiler=compiler,
                                target=target, backend=self.backend)
                        elif schedule.threads > 8:
                            from .default_plan_choice import with_default_choice
                            executable = with_default_choice(executable, compiler=compiler, target=target,
                                                             backend=self.backend)
            except BaseException:
                if previous_pool is None and self._owned_pool:
                    self.pool.close()
                    self.pool, self._owned_pool = None, False
                raise
            compiled = CompiledFunction(self, executable, schema, output_schema, schedule, self.backend)
            self._compiled[key] = compiled
            if len(self._compiled) > 64: self._compiled.popitem(last=False)
            if fresh_trace: self._remember_trace(trace_key, traced)
            return compiled

    def _remember_trace(self, key, traced):
        if key is None: return
        from .source_dependencies import dependency_key
        if key[1] != dependency_key(self.definition, compiler=self.compiler): return
        self._traces[key] = traced
        self._traces.move_to_end(key)
        if len(self._traces) > 64: self._traces.popitem(last=False)

    def prepare(self, *args, outputs=None, workspace=None, **kwargs):
        return self._prepare_call(args, kwargs, outputs, workspace, retained=True)

    def _prepare_call(self, args, kwargs, outputs, workspace, *, retained):
        with self._borrow():
            bound, arrays, schema = self._bind_for_compile(args, kwargs)
            return self._compile_bound(bound, schema)._prepare_bound(arrays, schema, outputs=outputs,
                workspace=workspace, retained=retained)

    def __getitem__(self, grid):
        from .source_grid import GridFunction
        return GridFunction(self, grid)

    def tune(self, *args, reference, rtol, atol, environment, configurations=None,
             input_reference=None, outputs=None, workspace=None, database=None, tuning=None, **kwargs):
        """Measure source specializations using the existing checked tuner."""
        from .source_tuning import tune_source
        with self._borrow():
            return tune_source(self, args, kwargs, reference=reference, rtol=rtol, atol=atol,
                environment=environment, configurations=configurations, input_reference=input_reference,
                outputs=outputs, workspace=workspace, database=database, tuning=tuning)

    def __call__(self, *args, outputs=None, workspace=None, **kwargs):
        with self._borrow():
            bound, arrays, schema = self._bind_for_compile(args, kwargs)
            compiled = self._compile_bound(bound, schema)
            if workspace is None and type(compiled) is CompiledFunction and compiled.output_schema is None:
                from .hot_binding import replay, MISS
                result = replay(self, compiled, arrays, schema, outputs)
                if result is not MISS:
                    return result
            if ((outputs is None or type(outputs) is np.ndarray) and workspace is None and self.resources is not None
                    and self.resources.cache_bytes and type(compiled) is CompiledFunction
                    and compiled.output_schema is None and self.pool is not None
                    and all(type(a) is np.ndarray and a.flags.c_contiguous and a.flags.aligned
                            for a in arrays.values())):
                cached = self._direct_panel_call
                if cached is None or cached[0] is not compiled:
                    cached = self._prepare_direct_panel(compiled, arrays, schema)
                if cached is not None:
                    _, buffers, call, binding, template = cached
                    if binding is not None:
                        result = np.empty_like(template) if outputs is None else outputs
                        if (result.shape == template.shape and result.dtype == template.dtype
                                and result.flags.c_contiguous and result.flags.aligned and result.flags.writeable
                                and (outputs is None or (result.strides == template.strides
                                     and not any(np.shares_memory(result, a) for a in arrays.values())))):
                            return binding.run(tuple(arrays[name] for name in buffers), result, call)
                    elif outputs is None:
                        for name, dest in buffers.items():
                            np.copyto(dest, arrays[name], casting='no')
                        return call().copy()
            with compiled._prepare_bound(arrays, schema, outputs=outputs, workspace=workspace,
                                         retained=False) as call:
                return call()

    def _prepare_direct_panel(self, compiled, arrays, schema):
        """Amortize task binding for cache-sized, pure matrix computations."""
        from .region_sme import REGIONS
        from .source_memory import MEMORY_OPS
        kernel = compiled.kernel
        if (not any(n.op in ('matmul', 'batched_matmul') for n in kernel.nodes)
                or any(n.op in REGIONS or n.op in MEMORY_OPS or n.op == 'buffer_input' for n in kernel.nodes)
                or not any(s.threads > 1 for s in compiled.stage_schedules)):
            return None
        import math
        out = kernel.outputs[0]
        size = sum(a.nbytes for a in arrays.values()) + math.prod(out.shape) * np.dtype(out.dtype.numpy_name).itemsize
        if size + compiled.workspace_bytes > self.resources.cache_bytes * self.resources.workers:
            return None
        # Compiler-owned addresses keep the worker descriptors valid when the
        # caller supplies new arrays. Never retain a caller's input or output.
        buffers = {name: a.copy() for name, a in arrays.items()}
        call = compiled._prepare_bound(buffers, schema, retained=True)
        try:
            from .panel_binding import PanelBinding
            template = call.outputs
            binding = PanelBinding.from_call(call, buffers.values(), template)
            replacement = (compiled, buffers, call, binding, template)
        except BaseException:
            call.close()
            raise
        previous = self._direct_panel_call
        self._direct_panel_call = replacement
        if previous is not None:
            previous[2].close()
        return self._direct_panel_call


_DEFAULT_TRACE = JITFunction._trace_bound
_DEFAULT_BIND = JITFunction._bind
_DEFAULT_COMPILE = JITFunction._compile_bound


def jit(function=None, *, compiler=None, target=None, schedule=None, backend='llvm', pool=None, policy=None,
        resources=None):
    """Compile source-backed array functions using the shared Arm compiler."""
    def decorate(value):
        return JITFunction(value, compiler=compiler, target=target, schedule=schedule,
                           backend=backend, pool=pool, policy=policy, resources=resources)
    return decorate if function is None else decorate(function)
