"""PyTorch dispatcher contracts for compiled source grids."""

from .jit import _owner_scope
from .torch import TorchKernel


class _TorchGrid(TorchKernel):
    def __init__(self, name, compiled, workspace_cache_bytes, **native_options):
        if not compiled.input_names:
            raise ValueError('registered grids require at least one non-coordinate tensor input')
        self._compiled_grid = compiled
        self._source_owner = compiled.function
        self._compiler = self._target = self._backend = self._schedule = None
        self._pool = getattr(compiled.function, 'pool', None)
        self._initialize(name, compiled.kernel, workspace_cache_bytes, executable=compiled, **native_options)

    @property
    def _input_nodes(self):
        return tuple(n for n in self._kernel.inputs if not n.attr('name').startswith('_aks_grid_id_'))

    def _output_shape(self, node): return self._compiled_grid.grid + node.shape

    def _check_process(self):
        super()._check_process()
        with _owner_scope(self._source_owner): pass

    def _execute(self, inputs):
        with _owner_scope(self._source_owner): return super()._execute(inputs)

    def _execute_direct(self, executable, arrays, outputs, workspace):
        if executable.core.schedule is not None:
            executable._prepare_numpy(arrays, outputs=outputs, workspace=workspace)()
            return
        # A composition retains repeated roots, but functional custom ops must
        # expose independent outputs to PyTorch's alias analysis.
        import numpy as np
        roots = {}
        canonical = tuple(roots.setdefault(node, out) for node, out in zip(executable.kernel.outputs, outputs))
        executable._prepare_numpy(arrays, outputs=canonical, workspace=workspace)()
        for source, out in zip(canonical, outputs):
            if source is not out: np.copyto(out, source)


def register_grid(name, compiled, *, workspace_cache_bytes=64 << 20, native_runtime=None,
                  native_dispatch=False, native_grad_gate=False):
    return _TorchGrid(name, compiled, workspace_cache_bytes, native_runtime=native_runtime,
                      native_dispatch=native_dispatch, native_grad_gate=native_grad_gate)
