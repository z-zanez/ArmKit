"""Optional zero-copy source JIT binding; no implicit autograd or device copies."""

import os

import torch

from .torch import _DTYPES, _numpy_view


_TYPES = {value: key for key, value in _DTYPES.items()}


def tensor_spec(tensor):
    if type(tensor) not in (torch.Tensor, torch.nn.Parameter):
        raise TypeError('direct JIT supports Tensor/Parameter; use a registered operator for fake tensors and subclasses')
    if tensor.device.type != 'cpu' or tensor.layout != torch.strided:
        raise ValueError('source JIT requires strided CPU tensors')
    if tensor.is_conj() or tensor.is_neg():
        raise ValueError('conjugate/negative view bits require explicit resolution')
    if tensor.dtype not in _TYPES:
        raise TypeError('unsupported JIT tensor dtype: '+str(tensor.dtype))
    return tuple(tensor.shape), _TYPES[tensor.dtype]


def _signature(tensor):
    shape, dtype = tensor_spec(tensor)
    return shape, dtype, tuple(tensor.stride()), tensor.storage_offset(), tensor.data_ptr()


def _check_grad(tensors):
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise RuntimeError('direct JIT has no autograd formula; use compiled.register_torch() with '
                           'register_autograd(), or explicitly use torch.no_grad()')


class _TorchCall:
    def __init__(self, native, inputs, outputs, workspace, modified=()):
        self.native, self.outputs = native, tuple(outputs)
        self.modified = tuple(dict.fromkeys((*modified, *outputs)))
        self.tensors = tuple(dict.fromkeys((*inputs.values(), *outputs,
                                           *((workspace,) if workspace is not None else ()))))
        self.signatures = tuple(_signature(t) for t in self.tensors)
        self.pid = os.getpid()

    def _validate(self, *, check_grad=True):
        if os.getpid() != self.pid:
            raise RuntimeError('prepared tensor JIT call cannot be used after fork')
        if tuple(_signature(t) for t in self.tensors) != self.signatures:
            raise ValueError('prepared PyTorch tensor metadata changed; prepare again')
        if check_grad: _check_grad(self.tensors)

    @property
    def graph(self):
        self._validate()
        return self.native.graph

    def __call__(self):
        self._validate()
        try:
            self.native()
        finally:
            # External writes must participate in saved-tensor version checks,
            # including an error after a partial native write.
            torch.autograd.graph.increment_version(self.modified)
        return self.outputs

    def close(self):
        if os.getpid() != self.pid:
            raise RuntimeError('prepared tensor JIT call cannot be used after fork')
        close = getattr(self.native, 'close', None)
        if close is not None: close()


def prepare_torch(compiled, inputs, outputs, workspace):
    from .jit import PreparedFunction
    if any(not isinstance(t, torch.Tensor) for t in inputs.values()):
        raise TypeError('PyTorch calls require PyTorch inputs and outputs')
    for tensor in inputs.values(): tensor_spec(tensor)
    if outputs is None:
        if hasattr(compiled.executable, 'allocate_outputs'):
            outputs = compiled.executable.allocate_outputs(framework='torch')
        elif compiled.schedule is None:
            roots = {index: torch.empty(compiled.kernel.nodes[index].shape,
                                       dtype=_DTYPES[compiled.kernel.nodes[index].dtype], device='cpu')
                     for index in set(compiled.executable.plan.output_ids)}
            outputs = tuple(roots[index] for index in compiled.executable.plan.output_ids)
        else:
            outputs = tuple(torch.empty(node.shape, dtype=_DTYPES[node.dtype], device='cpu')
                            for node in compiled.kernel.outputs)
    if any(not isinstance(t, torch.Tensor) for t in outputs):
        raise TypeError('PyTorch calls require PyTorch inputs and outputs')
    for tensor in outputs: tensor_spec(tensor)
    if workspace is not None:
        if not isinstance(workspace, torch.Tensor):
            raise TypeError('PyTorch workspace must be a CPU uint8 tensor')
        tensor_spec(workspace)
        if workspace.dtype != torch.uint8 or not workspace.is_contiguous():
            raise ValueError('PyTorch workspace must be contiguous uint8 storage')
    _check_grad((*inputs.values(), *outputs))
    arrays = {name: _numpy_view(tensor) for name, tensor in inputs.items()}
    unique = {id(tensor): _numpy_view(tensor) for tensor in outputs}
    output_arrays = tuple(unique[id(tensor)] for tensor in outputs)
    prepare = (compiled.executable.prepare_launch
               if compiled.schedule is not None and compiled.schedule.threads > 1 else compiled.executable.prepare)
    native = prepare(**arrays, outputs=output_arrays,
                     workspace=None if workspace is None else _numpy_view(workspace))
    from .access import input_accesses
    modified = tuple(inputs[r.name] for r in input_accesses(compiled.kernel) if r.write)
    call = _TorchCall(native, inputs, outputs, workspace, modified)
    bindings = ()
    if compiled.schedule is None:
        bindings = tuple(arrays.items()) + tuple(('_aks_output_'+str(i), a) for i, a in enumerate(output_arrays))
    return PreparedFunction(call, compiled.output_schema, bindings, compiled)
