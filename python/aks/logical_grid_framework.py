"""One-time framework imports and public-output ownership for logical search."""
import math
import numpy as np

from .jit import _is_torch_tensor,_is_dlpack


def _leaves(value):
    if type(value) in (tuple,list):
        for child in value:yield from _leaves(child)
    else:yield value


def prepare_entry(grid_function,args,kwargs,outputs,workspace,settings):
    """Return NumPy views plus the existing checked framework invocation layer.

    Source scalar values and unresolved Tile defaults are preserved. CPU
    DLPack producers are imported exactly once, before tile metadata binding;
    subsequent tracing/preparation uses views retaining those imported leases.
    """
    function=grid_function.function
    bound=function.definition.signature.bind(*args,**kwargs);bound.apply_defaults()
    leaves=tuple(v for value in (*bound.arguments.values(),outputs,workspace) for v in _leaves(value))
    torch=any(_is_torch_tensor(v) for v in leaves)
    dlpack=any(_is_dlpack(v) for v in leaves)
    if not torch and not dlpack:return args,kwargs,outputs,workspace,None
    if torch and dlpack:raise TypeError('source tuning cannot mix PyTorch and DLPack tensors')
    kind='torch' if torch else 'dlpack'
    originals=[];views={}
    def convert(value):
        if type(value) in (tuple,list):return type(value)(convert(v) for v in value)
        if type(value) is np.ndarray:
            if torch:raise TypeError('PyTorch tuning requires PyTorch source inputs')
            originals.append(value);return value
        if _is_torch_tensor(value):
            from .torch_jit import tensor_spec,_check_grad
            from .torch import _numpy_view
            tensor_spec(value);_check_grad((value,))
            originals.append(value)
            if id(value) not in views:views[id(value)]=_numpy_view(value)
            return views[id(value)]
        if _is_dlpack(value):
            from .dlpack_jit import import_tensor
            if id(value) not in views:
                lease=import_tensor(function,value)
                views[id(value)]=(lease,lease.numpy())
            lease,array=views[id(value)];originals.append(lease);return array
        return value
    for name,value in tuple(bound.arguments.items()):bound.arguments[name]=convert(value)
    # Inspect capacity without consuming a DLPack producer a second time.
    # FrameworkEntry accepts the imported lease and retains its lifetime.
    capacity=None
    if workspace is not None:
        if kind=='torch':
            from .torch_jit import tensor_spec
            tensor_spec(workspace)
            capacity=workspace.numel()*workspace.element_size()
        elif type(workspace) is np.ndarray:
            capacity=workspace.nbytes
        else:
            from .dlpack_jit import import_tensor
            if id(workspace) in views:
                workspace=views[id(workspace)][0]
            else:
                workspace=import_tensor(function,workspace)
            capacity=workspace.numpy().nbytes
    from .grid_budget import tuning_planning_budget
    budget=tuning_planning_budget(settings['workspace_limit'],workspace_capacity=capacity,
                                 caller_outputs=outputs is not None)
    from .grid_source_candidates import source_grid_candidates,bind_candidate
    candidates,_=source_grid_candidates(grid_function,bound.args,bound.kwargs,limit=1,_planning_budget=budget)
    if not candidates:raise RuntimeError('no supported logical candidate')
    representative=bind_candidate(function,bound.args,bound.kwargs,candidates[0].tiles)
    traced,arrays,schema=function._bind(representative.args,representative.kwargs)
    from .grid_context import grid_scope
    grid=grid_function._resolve(schema)
    with grid_scope(grid):kernel,structure=function._trace_bound(traced)
    if len(originals)!=len(arrays):raise ValueError('framework source binding differs from imported inputs')
    output_bytes=(0 if outputs is not None or structure==('none',()) else
                  math.prod(grid)*sum(math.prod(n.shape)*n.dtype.itemsize for n in kernel.outputs))
    if output_bytes>min(settings['workspace_limit'],settings['snapshot_limit']):
        raise ValueError('framework result allocation exceeds search budget')
    from .framework_tuning import FrameworkEntry
    entry=FrameworkEntry(function,dict(zip(arrays,originals)),kernel,schema,structure,
        outputs,workspace,grid,kind,_public_grid_outputs=True)
    entry.owned_output_bytes=output_bytes
    entry.caller_outputs=outputs is not None
    # Use the adapter's stable view identities, including repeated parameters.
    iterator=iter(entry.arrays.values())
    def replace(value):
        if type(value) in (tuple,list):return type(value)(replace(v) for v in value)
        return next(iterator) if type(value) is np.ndarray else value
    for name,value in tuple(bound.arguments.items()):bound.arguments[name]=replace(value)
    return bound.args,bound.kwargs,entry.output_tree(),entry.workspace_array,entry
