"""Framework source entries over the existing array/state tuning machinery."""

from collections.abc import Mapping

import numpy as np

from .access import input_accesses
from .frontend import _restore
from .jit import CompiledFunction, PreparedFunction, _is_torch_tensor, _is_dlpack


class _MeasuredEntry:
    def __init__(self, native, prepared):
        self.native, self.prepared = native, prepared
        self.outputs = native.outputs

    def __call__(self): return self.prepared()

    def close(self): self.prepared.close()


def create_entry(function, arrays, kernel, schema, structure, outputs, workspace, *, grid=()):
    leaves = () if outputs is None else FrameworkEntry._flatten(outputs, structure)
    values = (*arrays.values(), *leaves, workspace)
    if any(_is_torch_tensor(a) for a in values):
        return FrameworkEntry(function, arrays, kernel, schema, structure, outputs, workspace, grid, 'torch')
    if any(_is_dlpack(a) for a in values):
        return FrameworkEntry(function, arrays, kernel, schema, structure, outputs, workspace, grid, 'dlpack')
    return None


class FrameworkEntry:
    """Owns imported leases and version notifications; never copies input data."""
    def __init__(self, function, arrays, kernel, schema, structure, outputs, workspace, grid, kind,
                 *, _public_grid_outputs=False):
        self.function, self.kernel, self.schema, self.structure = function, kernel, schema, structure
        self.kind, self.grid = kind, tuple(grid)
        self.source_arrays=dict(arrays)
        self.public_grid_outputs=_public_grid_outputs
        hidden=_public_grid_outputs and structure==('none',())
        if hidden and outputs is not None:raise ValueError('no-result grids require outputs=None')
        nodes=() if hidden else kernel.outputs
        self.inputs = {n.attr('name'): arrays[n.attr('name')] for n in kernel.inputs
                       if n.attr('name') in arrays}
        self.workspace = workspace
        self._imports, self._views, self._leases, self._owners = {}, {}, [], {}
        if kind == 'torch':
            import torch
            from .torch import _DTYPES
            from .torch_jit import tensor_spec, _check_grad, _TorchCall
            if any(not _is_torch_tensor(a) for a in arrays.values()):
                raise TypeError('PyTorch tuning requires PyTorch source inputs')
            for tensor in arrays.values(): tensor_spec(tensor)
            if outputs is None:
                self.outputs = tuple(torch.empty(self.grid + n.shape, dtype=_DTYPES[n.dtype], device='cpu')
                                     for n in nodes)
            else: self.outputs = self._flatten(outputs, structure)
            if any(not _is_torch_tensor(t) for t in self.outputs):
                raise TypeError('PyTorch tuning requires PyTorch outputs')
            for tensor in self.outputs: tensor_spec(tensor)
            if workspace is not None:
                if not _is_torch_tensor(workspace): raise TypeError('PyTorch workspace must be a CPU uint8 tensor')
                tensor_spec(workspace)
                if workspace.dtype != torch.uint8 or not workspace.is_contiguous():
                    raise ValueError('PyTorch workspace must be contiguous uint8 storage')
            _check_grad((*arrays.values(), *self.outputs, *((workspace,) if workspace is not None else ())))
            self.modified = tuple(self.inputs[r.name] for r in input_accesses(kernel) if r.write)
            self.guard = _TorchCall(None, arrays, self.outputs, workspace, self.modified)
            self.metadata = dict(framework='cpu-pytorch', version=str(torch.__version__),
                grad_enabled=torch.is_grad_enabled(), inference_mode=torch.is_inference_mode_enabled(),
                inputs=[dict(requires_grad=t.requires_grad, inference=t.is_inference()) for t in arrays.values()],
                outputs=[dict(requires_grad=t.requires_grad, inference=t.is_inference()) for t in self.outputs])
        else:
            supplied = () if outputs is None else self._flatten(outputs, structure)
            if any(_is_torch_tensor(a) for a in (*arrays.values(), *supplied, workspace)):
                raise TypeError('DLPack tuning cannot mix PyTorch source tensors')
            self.outputs = (tuple(function._get_dlpack_runtime().from_buffer(np.empty(self.grid+n.shape, n.dtype.numpy_name))
                                  for n in nodes) if outputs is None else self._flatten(outputs, structure))
            self.metadata = dict(framework='cpu-dlpack', copy=False)
        self.arrays = {name: self.view(value) for name, value in arrays.items()}
        self.output_arrays = tuple(self.view(value) for value in self.outputs)
        self.workspace_array = None if workspace is None else self.view(workspace)
        self.check()

    @staticmethod
    def _flatten(value, schema):
        if schema is None: return (value,)
        tag, children = schema
        if type(value).__name__ != tag or len(value) != len(children):
            raise ValueError('reference/output containers must match source return structure')
        return tuple(a for item, child in zip(value, children) for a in FrameworkEntry._flatten(item, child))

    def view(self, value):
        if type(value) is np.ndarray: return value
        if id(value) not in self._views:
            if _is_torch_tensor(value):
                from .torch import _numpy_view
                from .torch_jit import tensor_spec
                tensor_spec(value)
                array = _numpy_view(value)
            elif _is_dlpack(value):
                from .dlpack_jit import import_tensor
                tensor = import_tensor(self.function, value)
                self._imports[id(value)] = tensor
                self._leases.append(tensor)
                array = tensor.numpy()
            else: raise TypeError('framework tuning references require CPU arrays or tensors')
            self._views[id(value)] = array
            self._owners[id(value)] = value
        return self._views[id(value)]

    def tree(self, value):
        if value is None: return None
        if isinstance(value, Mapping): return {k: self.tree(v) for k, v in value.items()}
        if type(value) in (tuple, list): return type(value)(self.tree(v) for v in value)
        return self.view(value)

    def check(self, *, restoring=False):
        if self.kind == 'torch':
            self.guard._validate(check_grad=not restoring)
            if not restoring:
                import torch
                if (torch.is_grad_enabled() != self.metadata['grad_enabled'] or
                        torch.is_inference_mode_enabled() != self.metadata['inference_mode']):
                    raise RuntimeError('PyTorch execution context changed during tuning')
        else:
            for tensor in self._leases: tensor._runtime._check_process()

    def _written(self):
        if self.kind == 'torch':
            import torch
            torch.autograd.graph.increment_version(self.guard.modified)

    def reset(self, state, outputs=None, refs=None):
        self.check()
        try:
            if state is not None: state.reset()
            else:
                from .tuning import _poison
                _poison(outputs, refs)
        finally: self._written()

    def restore(self, state):
        if state is None: return
        self.check(restoring=True)
        try: state.restore()
        finally: self._written()

    def measure(self, timer, call, repetitions):
        with call.prepared._borrow():
            self.check()
            try: return timer.measure(call.native, repetitions)
            finally: self._written()

    def wrap(self, config, executable, native):
        compiled = CompiledFunction(self.function, executable, self.schema, self.structure,
                                    None if config.partition is not None else config.schedule, config.backend)
        return self.wrap_compiled(compiled, native)

    def wrap_compiled(self, compiled, native):
        self.check()
        if self.kind == 'torch':
            from .torch_jit import _TorchCall
            call = _TorchCall(native, self.source_arrays if self.public_grid_outputs else self.inputs,
                              self.outputs, self.workspace, self.modified)
        else:
            from .dlpack_jit import _DLPackCall
            runtime = self.function._get_dlpack_runtime()
            results = tuple(self._imports[id(value)] if id(value) in self._imports else runtime.from_buffer(array)
                            for value, array in zip(self.outputs, self.output_arrays))
            call = _DLPackCall(native, results, {runtime, *(t._runtime for t in self._leases)})
        if self.public_grid_outputs and self.structure==('none',()):
            # The source restore protocol consumes one hidden completion leaf.
            # Its storage belongs to the candidate's physical grid, not to a
            # framework result tensor shared across different geometries.
            call.outputs=(None,)
        bindings = ()
        if self.grid:
            from .source_grid import PreparedGrid
            prepared = PreparedGrid(call, self.structure, compiled=compiled)
        else:
            if compiled.schedule is None:
                bindings = tuple((n, self.arrays[n]) for n in self.inputs) + tuple(
                    ('_aks_output_'+str(i), a) for i, a in enumerate(self.output_arrays))
            prepared = PreparedFunction(call, self.structure, bindings, compiled)
        return _MeasuredEntry(native, prepared)

    def output_tree(self):
        if self.public_grid_outputs and self.structure==('none',()):return None
        return _restore(self.structure, iter(self.output_arrays))
