"""Optional PyTorch dispatcher integration for generated CPU kernels."""

import os
import re
import threading

import numpy as np

try:
    import torch
except ImportError as error:
    raise ImportError('aks.torch requires the optional PyTorch dependency') from error

from .ir import Kernel
from .runtime import Compiler
from .schedule import Schedule
from .types import BroadcastDim, DType, FoldDim, MatchDim, MinimumDim, ProductDim, QuotientDim, SliceDim, WindowDim, TransposedWindowDim


_DTYPES = {DType.BOOL: torch.bool, DType.I8: torch.int8, DType.U8: torch.uint8,
           DType.I32: torch.int32, DType.F16: torch.float16, DType.BF16: torch.bfloat16,
           DType.F32: torch.float32, DType.F64: torch.float64}
_registration_lock = threading.Lock()
_native_registrations = {}


def _numpy_view(tensor):
    tensor = tensor.detach()
    if tensor.dtype == torch.bfloat16:
        from .bfloat16 import bfloat16_dtype
        return tensor.view(torch.uint16).numpy().view(bfloat16_dtype())
    return tensor.numpy()


def _after_fork():
    global _registration_lock
    _registration_lock = threading.Lock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)


def _dimension(dim, bindings):
    if isinstance(dim, TransposedWindowDim):
        extent, size = _dimension(dim.extent,bindings), _dimension(dim.size,bindings)
        torch._check(extent > 0,lambda: 'transposed convolution spatial inputs must be positive')
        torch._check(size > 0,lambda: 'transposed convolution kernels must be positive')
        result = (extent-1)*dim.stride+dim.dilation*(size-1)+1-dim.before-dim.after+dim.output_padding
        torch._check(result >= 0,lambda: 'transposed convolution output extent must be nonnegative')
        return result
    if isinstance(dim, MinimumDim):
        return torch.sym_min(_dimension(dim.left,bindings),_dimension(dim.right,bindings))
    if isinstance(dim, str):
        if dim not in bindings:
            raise ValueError(f'output dimension {dim} has no input binding')
        return bindings[dim]
    if isinstance(dim, ProductDim):
        import math
        return math.prod(_dimension(d, bindings) for d in dim.factors)
    if isinstance(dim, QuotientDim):
        extent = _dimension(dim.extent, bindings)
        torch._check(extent % dim.divisor == 0, lambda: 'group count must divide the channel dimension')
        return extent // dim.divisor
    if isinstance(dim, WindowDim):
        extent, size = _dimension(dim.extent, bindings), _dimension(dim.size, bindings)
        torch._check(size > 0, lambda: 'window size must be positive')
        return torch.sym_max(0, (extent + dim.before + dim.after - dim.dilation*(size-1)-1)//dim.stride+1)
    if isinstance(dim, FoldDim):
        expected = _dimension(WindowDim(dim.extent,dim.size,dim.stride,dim.dilation,dim.before,dim.after),bindings)
        torch._check(_dimension(dim.positions,bindings) == expected,lambda: 'fold positions must match window geometry')
        return _dimension(dim.extent,bindings)
    if isinstance(dim, MatchDim):
        left, right = _dimension(dim.left, bindings), _dimension(dim.right, bindings)
        torch._check(left == right, lambda: 'contracted dimensions must match pairwise')
        return left
    if isinstance(dim, BroadcastDim):
        return torch.broadcast_shapes((_dimension(dim.left, bindings),),
                                      (_dimension(dim.right, bindings),))[0]
    if isinstance(dim, SliceDim):
        size = _dimension(dim.extent, bindings)
        step = dim.step
        low, high = (0, size) if step > 0 else (-1, size - 1)
        def bound(value, default):
            if value is None:
                return default
            value = size + value if value < 0 else value
            return torch.sym_min(torch.sym_max(value, low), high)
        start = bound(dim.start, 0 if step > 0 else size - 1)
        stop = bound(dim.stop, size if step > 0 else -1)
        distance = stop - start if step > 0 else start - stop
        return torch.sym_max(0, (distance + abs(step) - 1) // abs(step))
    return dim


class TorchKernel:
    """A registered op, with explicit generated-kernel specialization.

    Calls take positional tensors in ``input_names`` order and return a tuple.
    Inputs are zero-copy views; outputs are fresh PyTorch allocations. Native
    execution remains synchronous and uses the ordinary checked kernel ABI.
    Mutable kernels declare the input list writable to PyTorch. custom_op bumps
    the list conservatively; the native dispatcher tracks actual modified inputs,
    including on execution failure.
    Only functional kernels accept an autograd formula.
    """

    def __init__(self, name, kernel, *, compiler=None, backend='llvm', schedule=None,
                 target=None, pool=None, workspace_cache_bytes=64 << 20, native_runtime=None, native_dispatch=False,
                 native_grad_gate=False):
        if backend not in ('llvm', 'c'):
            raise ValueError('backend must be llvm or c')
        if schedule is not None and not isinstance(schedule, Schedule):
            raise TypeError('schedule must be Schedule')
        self._backend = backend
        self._schedule = schedule or Schedule()
        self._compiler, self._target, self._pool = compiler or Compiler(), target, pool
        if (self._schedule.threads > 1) != (pool is not None):
            raise ValueError('a parallel schedule requires a pool; a serial schedule does not accept one')
        self._initialize(name, kernel, workspace_cache_bytes, native_runtime=native_runtime,
                         native_dispatch=native_dispatch, native_grad_gate=native_grad_gate)

    @classmethod
    def from_executable(cls, name, executable, *, workspace_cache_bytes=64 << 20, native_runtime=None,
                        native_dispatch=False, native_grad_gate=False):
        """Register a concrete loaded executable; never construct or call a compiler."""
        from .parallel import ParallelExecutable
        from .runtime import Executable
        from .composition import CompiledComposition
        from .plan_choice import ChoiceExecutable
        if type(executable) not in (Executable, ParallelExecutable, CompiledComposition, ChoiceExecutable):
            raise TypeError('expected a compiled serial, parallel, composed or guarded executable')
        if type(executable) is CompiledComposition and (native_runtime is not None or native_dispatch or native_grad_gate):
            raise ValueError('composed operators use the graph runtime, not the single-kernel native Tensor entry')
        if not executable.kernel.is_concrete:
            raise ValueError('loaded executables must have concrete shapes')
        result = cls.__new__(cls)
        result._compiler = result._target = result._backend = None
        result._pool = (executable.executable.pool if type(executable) is CompiledComposition else
                        executable.pool if type(executable) in (ParallelExecutable, ChoiceExecutable) else None)
        result._schedule = None
        result._initialize(name, executable.kernel, workspace_cache_bytes, executable=executable,
                           native_runtime=native_runtime,native_dispatch=native_dispatch, native_grad_gate=native_grad_gate)
        return result

    def _initialize(self, name, kernel, workspace_cache_bytes, *, executable=None, native_runtime=None,
                    native_dispatch=False, native_grad_gate=False):
        if not hasattr(torch.library, 'custom_op'):
            raise RuntimeError('aks.torch requires PyTorch 2.4 or newer')
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z_]\w*::[A-Za-z_]\w*', name, flags=re.ASCII):
            raise ValueError('operator name must be namespace::name')
        namespace, operation = name.split('::')
        if namespace in ('aten', 'prim', 'prims'):
            raise ValueError('use an application namespace, not a reserved PyTorch namespace')
        if not isinstance(kernel, Kernel) or not kernel.inputs:
            raise ValueError('a Kernel with at least one tensor input is required')
        from .access import input_accesses
        access = input_accesses(kernel)
        self._mutates_inputs = any(r.write for r in access)
        if any(node.dtype not in _DTYPES for node in kernel.inputs + kernel.outputs):
            raise NotImplementedError('BF16 storage needs a separate zero-copy adapter')
        if type(workspace_cache_bytes) is not int or workspace_cache_bytes < 0:
            raise ValueError('workspace_cache_bytes must be a nonnegative integer')
        self._kernel = kernel
        if native_runtime is not None:
            from .torch_native import NativeTorchRuntime
            if not isinstance(native_runtime, NativeTorchRuntime):
                raise TypeError('native_runtime must be NativeTorchRuntime')
        self._native_runtime = native_runtime
        if type(native_dispatch) is not bool or (native_dispatch and native_runtime is None):
            raise ValueError('native_dispatch must be Boolean and requires native_runtime')
        self._use_native_dispatch = native_dispatch
        if type(native_grad_gate) is not bool or (native_grad_gate and not native_dispatch):
            raise ValueError('native_grad_gate must be Boolean and requires native_dispatch')
        if native_grad_gate and self._mutates_inputs:
            raise ValueError('native_grad_gate requires a functional kernel')
        self._native_entries = {}
        self._fixed_executable = executable
        self._cache_bytes = workspace_cache_bytes
        self._pid = os.getpid()
        self._cache = {} if executable is None else {(): executable}
        self._cache_lock = threading.Lock()
        self._local = threading.local()
        self._autograd_registered = False
        self._autograd_callbacks = None

        def schema_outputs(outputs):
            if not self._mutates_inputs:
                return outputs
            return outputs[0] if len(kernel.outputs) == 1 else tuple(outputs)

        def cpu_impl(inputs):
            return schema_outputs(self._execute(inputs))

        def fake_impl(inputs):
            bindings = self._validate(inputs, fake=True)
            # Contraction guards may occur only in intermediate matrix shapes.
            for node in kernel.nodes:
                if node.op in {'axis_extent','axis_indices'}:
                    torch._check(_dimension(node.args[0].shape[node.attr('axis')],bindings) <= 2147483647,
                                 lambda: 'axis metadata requires an extent that fits INT32')
                if node.op == 'segment_sum' or (node.op == 'bounds_check' and node.attr('operation') == 'segment_sum'):
                    torch._check(_dimension(node.args[1].shape[0],bindings) >= 1,
                                 lambda: 'segment offsets must include at least the initial zero')
                if node.op == 'shape_guard':
                    for shape in node.attr('checks'):
                        for dim in shape: _dimension(dim,bindings)
                for dim in node.shape:
                    if isinstance(dim, (ProductDim, MatchDim, MinimumDim, QuotientDim, WindowDim, TransposedWindowDim, FoldDim)):
                        _dimension(dim, bindings)
            return schema_outputs([torch.empty(tuple(_dimension(d, bindings) for d in self._output_shape(node)),
                                                dtype=_DTYPES[node.dtype], device=inputs[0].device)
                                   for node in kernel.outputs])

        returns = ('Tensor' if len(kernel.outputs) == 1 else
                   '(' + ', '.join('Tensor' for _ in kernel.outputs) + ')')
        schema = '(Tensor(a!)[] inputs) -> ' + returns if self._mutates_inputs else '(Tensor[] inputs) -> Tensor[]'

        with _registration_lock:
            if hasattr(getattr(torch.ops, namespace), operation):
                raise ValueError(f'operator {name} is already registered')
            autograd_operation = operation + '__aks_autograd'
            if native_grad_gate and hasattr(getattr(torch.ops, namespace), autograd_operation):
                raise ValueError(f'operator {namespace}::{autograd_operation} is already registered')
            if native_dispatch:
                self._definition_library = torch.library.Library(namespace,'FRAGMENT')
                self._definition_library.define(operation + schema)
                initial = None
                if executable is not None:
                    entry = native_runtime.bind(executable)
                    self._native_entries[executable] = entry
                    initial = entry.capsule
                    # A fixed grid may create its worker pool while binding.
                    self._pool = entry.pool
                def resolve(inputs):
                    return self._native_prepare(inputs)[1].capsule
                self._dispatch_handle = native_runtime._module.register_dispatch(
                    name,resolve,self._pool,workspace_cache_bytes,initial)
                self._op = getattr(getattr(torch.ops,namespace),operation).default
                torch.library.register_fake(self._op,fake_impl,lib=self._definition_library)
                def setup(ctx,inputs,output):
                    callbacks = self._autograd_callbacks
                    ctx._aks_backward = None if callbacks is None else callbacks[0]
                    if callbacks is not None and callbacks[1] is not None:
                        callbacks[1](ctx,inputs=inputs,output=output)
                def backward(ctx,gradients):
                    if ctx._aks_backward is None:
                        raise RuntimeError('no autograd formula registered for '+name)
                    return ctx._aks_backward(ctx,gradients)
                autograd_op = self._op
                if native_grad_gate:
                    self._definition_library.define(autograd_operation+'(Tensor[] inputs) -> Tensor[]')
                    autograd_op = getattr(getattr(torch.ops,namespace),autograd_operation).default
                    torch.library.register_fake(autograd_op,fake_impl,lib=self._definition_library)
                    self._grad_gate_handle = native_runtime._module.register_grad_gate(
                        name,namespace+'::'+autograd_operation,self._dispatch_handle)
                if not self._mutates_inputs:
                    torch.library.register_autograd(autograd_op,backward,setup_context=setup,lib=self._definition_library)
                # Registrations have process lifetime, like custom_op. Keep all native owners live.
                _native_registrations[name] = self
            else:
                # PyTorch auto-functionalization accepts fixed Tensor returns,
                # but not a Tensor[] return from a mutable custom operator.
                self._op = torch.library.custom_op(name, cpu_impl,
                    mutates_args=('inputs',) if self._mutates_inputs else (), device_types='cpu',
                    schema=schema)
                self._op.register_fake(fake_impl)
            # These fallbacks otherwise copy before the CPU implementation sees the view.
            self._view_library = torch.library.Library(namespace, 'FRAGMENT')
            def reject_view_bits(inputs):
                raise ValueError('conjugate/negative view bits require explicit resolution before the call')
            self._view_library.impl(operation, reject_view_bits, 'Negative')
            self._view_library.impl(operation, reject_view_bits, 'Conjugate')
            if native_grad_gate:
                self._view_library.impl(autograd_operation, reject_view_bits, 'Negative')
                self._view_library.impl(autograd_operation, reject_view_bits, 'Conjugate')

    @property
    def _input_nodes(self): return self._kernel.inputs

    def _output_shape(self, node): return node.shape

    @property
    def input_names(self):
        return tuple(node.attr('name') for node in self._input_nodes)

    @property
    def torch_op(self):
        """Underlying custom op; mutable kernels have fixed-arity Tensor returns.

        A mutable single-output op returns one Tensor; other mutable ops return
        a tuple. Functional ops retain Tensor[] returns. The public call always
        returns a tuple.
        """
        return self._op

    def __call__(self, *inputs):
        result = self._op(list(inputs))
        return (result,) if self._mutates_inputs and len(self._kernel.outputs) == 1 else tuple(result)

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError('create a new TorchKernel in the child process before native execution')

    def _validate(self, inputs, *, fake=False):
        if len(inputs) != len(self._input_nodes):
            raise ValueError(f'expected {len(self._input_nodes)} inputs in {self.input_names} order')
        bindings = {}
        for node, tensor in zip(self._input_nodes, inputs):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError('all inputs must be PyTorch tensors')
            if tensor.layout != torch.strided or tensor.device.type not in (('cpu', 'meta') if fake else ('cpu',)):
                raise ValueError('generated kernels require strided CPU tensors')
            if tensor.dtype != _DTYPES[node.dtype] or tensor.ndim != len(node.shape):
                raise ValueError(f'{node.attr("name")}: input dtype or rank does not match the kernel')
            if tensor.is_conj() or tensor.is_neg():
                raise ValueError('conjugate/negative view bits require explicit resolution before the call')
            for dim, actual in zip(node.shape, tensor.shape):
                expected = bindings.setdefault(dim, actual) if isinstance(dim, str) else _dimension(dim, bindings)
                torch._check(actual == expected, lambda: 'input shape or shared symbolic dimension mismatch')
        return bindings

    def _prepare(self, inputs):
        self._check_process()
        self._validate(inputs)
        arrays = {name: _numpy_view(tensor) for name, tensor in zip(self.input_names, inputs)}
        if self._fixed_executable is not None:
            return self._fixed_executable, arrays
        bindings = self._kernel.input_bindings(arrays)
        return self._resolve(bindings), arrays

    def _resolve(self, bindings):
        key = tuple(bindings.items())
        with self._cache_lock:
            executable = self._cache.get(key)
            if executable is None:
                concrete = self._kernel if self._kernel.is_concrete else self._kernel.specialize(bindings)
                options = dict(backend=self._backend, schedule=self._schedule)
                if self._target is not None:
                    options['target'] = self._target
                if self._pool is not None:
                    options['pool'] = self._pool
                executable = self._compiler.build(concrete, **options)
                self._cache[key] = executable
        return executable

    def _native_prepare(self, inputs):
        self._check_process()
        if self._fixed_executable is None:
            executable = self._resolve(self._validate(inputs))
        else:
            executable = self._fixed_executable
        with self._cache_lock:
            entry = self._native_entries.get(executable)
            if entry is None:
                entry = self._native_runtime.bind(executable)
                self._native_entries[executable] = entry
        return executable, entry

    def precompile(self, *inputs):
        """Validate/prepare this shape without execution; AOT registrations do not compile."""
        if self._native_runtime is not None:
            self._check_process()
            self._validate(inputs)
            executable,entry = self._native_prepare(inputs)
            if self._use_native_dispatch:
                self._native_runtime._module.dispatch_add(self._dispatch_handle,entry.capsule)
            return executable
        return self._prepare(inputs)[0]

    def cache_info(self):
        self._check_process()
        with self._cache_lock:
            count = len(self._cache)
        workspace = getattr(self._local, 'workspace', None)
        retained = (self._native_runtime._module.dispatch_workspace_bytes(self._dispatch_handle)
                    if self._use_native_dispatch else (0 if workspace is None else workspace.nbytes))
        return {'specializations': count,
                'current_thread_workspace_bytes': retained,
                'per_thread_workspace_cache_limit': self._cache_bytes}

    def _execute(self, inputs):
        if self._native_runtime is not None:
            return self._execute_native(inputs)
        executable, arrays = self._prepare(inputs)
        outputs = [torch.empty(self._output_shape(node), dtype=_DTYPES[node.dtype], device='cpu')
                   for node in executable.kernel.outputs]
        from .composition import CompiledComposition
        composed = type(executable) is CompiledComposition
        repeated = {}
        if composed:
            roots = {}
            for i, root in enumerate(executable.plan.output_ids):
                if root in roots:
                    repeated[i] = roots[root]
                    outputs[i] = outputs[roots[root]]
                else:
                    roots[root] = i
        output_views = tuple(_numpy_view(tensor) for tensor in outputs)
        if composed:
            output_views = tuple(output_views[repeated.get(i, i)] for i in range(len(outputs)))
        # Lease one per-thread buffer: nested or concurrent calls never share it.
        workspace = getattr(self._local, 'workspace', None)
        self._local.workspace = None
        try:
            if workspace is None or workspace.nbytes < executable.workspace_bytes:
                workspace = np.empty(executable.workspace_bytes, dtype=np.uint8)
            if composed:
                executable.prepare(**arrays, outputs=output_views, workspace=workspace)()
            else:
                self._execute_direct(executable, arrays, output_views, workspace)
        finally:
            if workspace is not None and workspace.nbytes <= self._cache_bytes:
                retained = getattr(self._local, 'workspace', None)
                if retained is None or retained.nbytes < workspace.nbytes:
                    self._local.workspace = workspace
        # PyTorch functional custom ops cannot expose aliases between outputs.
        for index in repeated: outputs[index] = outputs[index].clone()
        return outputs

    def _execute_direct(self, executable, arrays, outputs, workspace):
        executable(**arrays, outputs=outputs, workspace=workspace)

    def _execute_native(self, inputs):
        executable, entry = self._native_prepare(inputs)
        workspace = getattr(self._local, 'workspace', None)
        self._local.workspace = None
        try:
            if workspace is None or workspace.nbytes < executable.workspace_bytes:
                workspace = torch.empty(executable.workspace_bytes, dtype=torch.uint8, device='cpu')
            # custom_op already bumps the declared mutable input-list versions.
            return (entry(inputs, workspace, _track_mutation=False) if self._mutates_inputs
                    else entry(inputs, workspace))
        finally:
            if workspace is not None and workspace.nbytes <= self._cache_bytes:
                retained = getattr(self._local, 'workspace', None)
                if retained is None or retained.nbytes < workspace.nbytes:
                    self._local.workspace = workspace

    def register_autograd(self, backward, *, setup_context=None):
        """Register explicit traceable callbacks using PyTorch's Tensor[] schema.

        setup_context receives inputs=(operand_list,) and output=output_list.
        backward receives (ctx, gradient_list) and returns one list of input
        gradients. Use other registered generated kernels for native backward.
        """
        self._check_process()
        if self._mutates_inputs:
            raise NotImplementedError('autograd registration requires a functional kernel without modified inputs')
        if not callable(backward) or (setup_context is not None and not callable(setup_context)):
            raise TypeError('autograd callbacks must be callable')
        with self._cache_lock:
            if self._autograd_registered:
                raise ValueError('an autograd formula is already registered for this operator')
            if self._use_native_dispatch:
                self._autograd_callbacks = (backward,setup_context)
            else:
                self._op.register_autograd(backward, setup_context=setup_context)
            self._autograd_registered = True


def register_kernel(name, kernel, **options):
    """Register a generated CPU kernel without making Torch mandatory for aks."""
    return TorchKernel(name, kernel, **options)


def register_executable(name, executable, *, workspace_cache_bytes=64 << 20, native_runtime=None,
                        native_dispatch=False, native_grad_gate=False):
    """Register a compiled or bundle-loaded operator, retaining its checked native ABI.

    The registration keeps the executable alive but does not own/close its pool.
    Shapes remain fixed; mismatches fail without JIT fallback. Load only trusted
    bundles using OperatorBundle.load before passing their executable here.
    """
    return TorchKernel.from_executable(name, executable, workspace_cache_bytes=workspace_cache_bytes,
                                       native_runtime=native_runtime,native_dispatch=native_dispatch,
                                       native_grad_gate=native_grad_gate)
