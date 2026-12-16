"""Keep common source identity when partitioning weighted translated views."""
import math
from dataclasses import replace
from .access_analysis import AccessAnalysis
from .ir import Kernel, input_tensor
from .weighted_neighborhood import linear_terms


def partition_affine(kernel, schedule):
    """Partition translated read regions without changing the arithmetic DAG."""
    if schedule.matrix_engine != 'sve' or schedule.task_shape or len(kernel.outputs) != 1:
        return None
    from .transforms import common_subexpressions
    original = kernel
    kernel = common_subexpressions(kernel)
    output = kernel.outputs[0]
    shape, axis = output.shape, schedule.task_axis
    allowed = {'input', 'index', 'transpose', 'constant', 'add', 'sub', 'mul', 'fma', 'cast'}
    if (not shape or axis >= len(shape) or not math.prod(shape)
            or any(node.op not in allowed for node in kernel.nodes)):
        return None
    reads = AccessAnalysis().reads(output)
    if not reads:
        return None
    fields, frontiers = {}, {}
    for read in reads:
        node, view = read.node, read.view
        if not node.shape:
            continue
        if (node.shape != shape or len(view.leaf.shape) != len(shape)
                or any(a.input_axis != i or a.multiplier < 1 for i, a in enumerate(view.axes))):
            return None
        fields.setdefault(view.leaf, []).append(view)
        frontiers[node] = view
    if not any(len({view.origin for view in views}) > 1 for views in fields.values()):
        return None
    from .partition import PartitionTask, PartitionPlan, _Rewrite
    from .ir import _rebuild
    count = shape[axis]
    rows = schedule.task_rows or math.ceil(count / schedule.threads)
    tasks = []
    for start in range(0, count, rows):
        stop = min(start + rows, count)
        rewrite, bound, lows = _Rewrite(), {}, {}
        for source, views in fields.items():
            low = min(v.origin[axis] + start * v.axes[axis].multiplier for v in views)
            high = max(v.origin[axis] + (stop - 1) * v.axes[axis].multiplier + 1 for v in views)
            bound[source] = rewrite._input(source, axis, low, high)
            lows[source] = low
        memo = {}

        def rebuild(node):
            if node not in memo:
                if node in frontiers:
                    view = frontiers[node]
                    offsets = list(view.origin)
                    offsets[axis] += start * view.axes[axis].multiplier - lows[view.leaf]
                    sizes = list(shape)
                    sizes[axis] = stop - start
                    value = bound[view.leaf][tuple(slice(p, p+n*a.multiplier, a.multiplier)
                                                  for p, n, a in zip(offsets, sizes, view.axes))]
                elif not node.shape:
                    value = rewrite.whole(node)
                else:
                    value = _rebuild(node.op, tuple(rebuild(arg) for arg in node.args),
                                     dict(node.attrs), node.dtype)
                memo[node] = replace(value, source=node.source)
            return memo[node]

        child = Kernel(kernel.name + '_task', rebuild(output), locations=kernel.locations)
        tasks.append(PartitionTask(start, stop, child, tuple(rewrite.bindings)))
    return PartitionPlan(original, tuple(tasks), 1, rows, axis)


def partition_weighted(kernel,schedule):
    if (schedule.matrix_engine!='sme' or schedule.math_mode!='fast' or schedule.task_axis
            or len(kernel.outputs)!=1
            or kernel.outputs[0].dtype.value!='f64' or len(kernel.outputs[0].shape)!=2):
        return None
    try:
        terms=linear_terms(kernel.outputs[0])
    except NotImplementedError:
        return None
    analysis=AccessAnalysis()
    views=[analysis.view(node) for _,node in terms]
    if (any(view is None or len(view.leaf.shape)!=2 or
            any(axis.input_axis!=i or axis.multiplier!=1 for i,axis in enumerate(view.axes)) for view in views)
            or any(view.leaf is not views[0].leaf for view in views)):
        return None
    from .partition import InputBinding, PartitionTask, PartitionPlan, _Rewrite
    source=views[0].leaf
    low=min(view.origin[0] for view in views)
    high=max(view.origin[0] for view in views)
    m,n=kernel.outputs[0].shape
    if not m or not n or m%8:
        return None
    if schedule.task_shape and (len(schedule.task_shape)!=2 or not all(schedule.task_shape)):
        return None
    if schedule.task_shape:
        rows, columns = schedule.task_shape
        if rows % 8:
            return None
    else:
        rows = schedule.task_rows or max(8, math.ceil(m / (8 * schedule.threads)) * 8)
        columns = n
    if rows%8:
        raise ValueError('weighted-neighborhood tasks require complete eight-row tiles')
    left = min(view.origin[1] for view in views)
    right = max(view.origin[1] for view in views)
    tasks=[]
    for start in range(0,m,rows):
        stop=min(start+rows,m)
        for column in range(0,n,columns):
            end=min(n,column+columns)
            rewrite=_Rewrite()
            name='task_input_0'
            split_panel = columns < n and m >= schedule.tile[0]*schedule.threads
            column_origin = column + left if split_panel else 0
            field = source[:, column_origin:end+right] if split_panel else source
            bound=input_tensor(name,(stop-start+high-low,field.shape[1]),source.dtype)
            rewrite.bindings.append(InputBinding(name,field,0,start+low,stop+high))
            result=None
            for (coefficient,_),view in zip(terms,views):
                y,x=view.origin
                value=rewrite.whole(coefficient)*bound[y-low:y-low+stop-start,x+column-column_origin:x+end-column_origin]
                result=value if result is None else result+value
            child=Kernel(kernel.name+'_task',result,locations=kernel.locations)
            bounds = ((start, stop), (column, end)) if schedule.task_shape else ()
            tasks.append(PartitionTask(start, stop, child, tuple(rewrite.bindings), bounds))
    if schedule.task_shape:
        return PartitionPlan(kernel,tuple(tasks),(8,1),0,task_shape=schedule.task_shape)
    return PartitionPlan(kernel,tuple(tasks),8,rows,0)
