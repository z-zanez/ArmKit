"""Framework bindings for joined source-grid execution, without tensor copies."""

import math

import numpy as np


def prepare_torch_grid(compiled, inputs, outputs, workspace):
    import torch
    from .torch import _DTYPES, _numpy_view
    from .torch_jit import tensor_spec, _check_grad, _TorchCall
    from .access import input_accesses

    if any(not isinstance(t, torch.Tensor) for t in inputs.values()):
        raise TypeError('PyTorch grid calls require PyTorch inputs and outputs')
    for tensor in inputs.values(): tensor_spec(tensor)
    if outputs is None:
        nodes = compiled.kernel.outputs
        keys = nodes if compiled.core.schedule is None else tuple(range(len(nodes)))
        allocated = {key: torch.empty(compiled.grid + n.shape, dtype=_DTYPES[n.dtype], device='cpu')
                     for key, n in zip(keys, nodes)}
        outputs = tuple(allocated[key] for key in keys)
    if any(not isinstance(t, torch.Tensor) for t in outputs):
        raise TypeError('PyTorch grid calls require PyTorch inputs and outputs')
    for tensor in outputs: tensor_spec(tensor)
    if workspace is not None:
        if not isinstance(workspace, torch.Tensor):
            raise TypeError('PyTorch grid workspace must be a CPU uint8 tensor')
        tensor_spec(workspace)
        if workspace.dtype != torch.uint8 or not workspace.is_contiguous():
            raise ValueError('PyTorch grid workspace must be contiguous uint8 storage')
    _check_grad((*inputs.values(), *outputs))
    arrays = {name: _numpy_view(t) for name, t in inputs.items()}
    native = compiled._prepare_numpy(arrays, outputs=tuple(_numpy_view(t) for t in outputs),
        workspace=None if workspace is None else _numpy_view(workspace))
    modified = tuple(inputs[r.name] for r in input_accesses(compiled.kernel) if r.write) if math.prod(compiled.grid) else ()
    return _TorchCall(native, inputs, outputs, workspace, modified)


def prepare_dlpack_grid(compiled, inputs, outputs, workspace):
    from .dlpack_jit import import_tensor, _DLPackCall
    imports, leases, views = {}, [], {}

    def view(value):
        if type(value) is np.ndarray: return value
        if id(value) not in imports:
            tensor = import_tensor(compiled.function, value)
            imports[id(value)] = tensor
            views[id(value)] = tensor.numpy()
            leases.append(tensor)
        return views[id(value)]

    arrays = {name: view(value) for name, value in inputs.items()}
    output_arrays = None if outputs is None else tuple(view(value) for value in outputs)
    native = compiled._prepare_numpy(arrays, outputs=output_arrays,
        workspace=None if workspace is None else view(workspace))
    runtime = compiled.function._get_dlpack_runtime()
    results = {id(array): imports[id(value)] for value, array in zip(outputs or (), output_arrays or ())
               if id(value) in imports}
    for array in native.outputs:
        if id(array) not in results: results[id(array)] = runtime.from_buffer(array)
    return _DLPackCall(native, (results[id(a)] for a in native.outputs),
                       {runtime, *(t._runtime for t in leases)})
