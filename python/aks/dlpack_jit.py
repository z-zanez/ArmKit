"""Source binding using owned CPU DLPack leases, never implicit data copies."""

import numpy as np

from .dlpack import DLPackTensor


def import_tensor(function, value):
    if isinstance(value, DLPackTensor):
        function._adopt_dlpack_runtime(value._runtime)
        return value
    if tuple(value.__dlpack_device__()) != (1, 0):
        raise BufferError('source JIT requires CPU DLPack device (1, 0)')
    return function._get_dlpack_runtime().from_dlpack(value, copy=False)


class _DLPackCall:
    def __init__(self, native, outputs, runtimes):
        self.native, self.outputs, self.runtimes = native, tuple(outputs), tuple(runtimes)

    def _check(self):
        for runtime in self.runtimes: runtime._check_process()

    @property
    def graph(self):
        self._check()
        return self.native.graph

    def __call__(self):
        self._check()
        self.native()
        return self.outputs

    def close(self):
        self._check()
        close = getattr(self.native, 'close', None)
        if close is not None: close()


def prepare_dlpack(compiled, inputs, outputs, workspace):
    from .jit import PreparedFunction, _is_torch_tensor
    if any(_is_torch_tensor(v) for v in (*inputs.values(), *(outputs or ()), workspace)):
        raise TypeError('use the PyTorch source path for PyTorch inputs, outputs and workspace')
    imports, arrays, leases = {}, {}, []
    def view(value):
        if isinstance(value, np.ndarray): return value
        if id(value) not in imports:
            tensor = import_tensor(compiled.function, value)
            imports[id(value)] = tensor
            arrays[id(value)] = tensor.numpy()
            leases.append(tensor)
        return arrays[id(value)]
    input_arrays = {name: view(value) for name, value in inputs.items()}
    output_arrays = None if outputs is None else tuple(view(value) for value in outputs)
    workspace_array = None if workspace is None else view(workspace)
    prepare = (compiled.executable.prepare_launch
               if compiled.schedule is not None and compiled.schedule.threads > 1 else compiled.executable.prepare)
    native = prepare(**input_arrays, outputs=output_arrays, workspace=workspace_array)
    runtime = compiled.function._get_dlpack_runtime()
    result = {id(array): imports[id(value)] for value, array in zip(outputs or (), output_arrays or ())
              if id(value) in imports}
    for array in native.outputs:
        if id(array) not in result: result[id(array)] = runtime.from_buffer(array)
    call = _DLPackCall(native, (result[id(a)] for a in native.outputs),
                       {runtime, *(t._runtime for t in leases)})
    bindings = ()
    if compiled.schedule is None:
        bindings = tuple(input_arrays.items()) + tuple(('_aks_output_'+str(i), a) for i, a in enumerate(native.outputs))
    return PreparedFunction(call, compiled.output_schema, bindings, compiled)
