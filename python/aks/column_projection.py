"""Project row-dependent, column-independent loop graphs onto a column interval."""
from aks.control_flow import loop_region
from aks.ir import Kernel, _rebuild, arange, input_tensor
from aks.seed_window import lane_affine


class UnsupportedProjection(Exception):
    pass


def project_columns(kernel, start, stop):
    if len(kernel.outputs) != 1 or len(kernel.outputs[0].shape) != 2:
        return None
    rows, cols = kernel.outputs[0].shape
    if not (0 <= start < stop <= cols and 0 < rows * cols < 2**31):
        return None
    length = stop - start
    plane, flat = (rows, cols), (rows * cols,)
    projected = {plane: (rows, length), flat: (rows * length,)}
    floats = {"f32", "f64"}
    arithmetic = {"add", "sub", "mul", "div"}
    visited = {}
    regions = {}

    def require(condition):
        if not condition:
            raise UnsupportedProjection

    def region_body(loop):
        trips = loop.args[0]
        require(trips.op == "constant" and trips.dtype.value == "i32" and 0 < trips.attr("value") < 2**31)
        body = loop_region(loop)
        key = loop.attr("body"), trips.attr("value")
        if key in regions:
            return regions[key]
        require(all(n.op in arithmetic | {"constant","input","reshape","arange","gather","scatter"}
                    for n in body.semantic_nodes))
        affine = lane_affine(cols, trips.attr("value"))
        iteration = input_tensor("iteration", (), "i32")
        memo = {}
        def address(index):
            form = affine(index)
            require(form is not None and index.shape == (cols,))
            step, lane, offset = form
            end = offset + (trips.attr("value")-1) * step
            require(lane == 1 and step % cols == offset % cols == 0 and
                    min(offset,end) >= 0 and max(offset,end) + cols <= rows * cols)
            return (iteration * (step//cols) + offset//cols) * length + arange(0,length)

        def rewrite(n):
            if n in memo:
                return memo[n]
            require(n.dtype.value in floats)
            if n.op == "input":
                require(n.shape in projected)
                value = input_tensor(n.attr("name"),projected[n.shape],n.dtype)
            elif n.op == "reshape":
                require(n.shape == flat and n.args[0].shape == plane)
                value = rewrite(n.args[0]).reshape(*projected[flat])
            elif n.op == "gather":
                base, idx, mask, fill = n.args
                require(base.shape == flat and mask.op=="constant" and mask.attr("value") is True and
                        fill.op=="constant" and not fill.shape)
                value = _rebuild(n.op,(rewrite(base),address(idx),mask,fill),dict(n.attrs),n.dtype)
            elif n.op == "scatter":
                base, idx, vals, mask = n.args
                require(base.op=="input" and base.shape==flat and n.attr("reduction")=="replace" and
                        mask.op=="constant" and mask.attr("value") is True)
                value = _rebuild(n.op,(rewrite(base),address(idx),rewrite(vals),mask),dict(n.attrs),n.dtype)
            elif n.op == "constant" and not n.shape:
                value = n
            else:
                require(n.op in arithmetic and n.shape in ((),(cols,)))
                value = _rebuild(n.op,tuple(map(rewrite,n.args)),dict(n.attrs),n.dtype)
            memo[n] = value
            return value
        require(all(n.op=="scatter" and n.args[0].op=="input" and
                    n.args[0].attr("name")==f"state_{i}" for i,n in enumerate(body.outputs)))
        result=Kernel(body.name,tuple(map(rewrite,body.outputs))).to_json(include_sources=False,compact=True)
        regions[key]=result
        return result

    def rewrite(n):
        if n in visited:
            return visited[n]
        if n.op=="constant" and not n.shape:
            value=n
        elif n.op=="input" and n.shape==plane and n.dtype.value in floats:
            value=input_tensor(n.attr("name"),projected[plane],n.dtype)
        elif n.op=="reshape" and n.shape in projected and n.args[0].shape in projected:
            value=rewrite(n.args[0]).reshape(*projected[n.shape])
        elif n.op in arithmetic and n.dtype.value in floats and n.shape in projected:
            value=_rebuild(n.op,tuple(map(rewrite,n.args)),dict(n.attrs),n.dtype)
        elif n.op=="loop_result" and n.shape==flat:
            attrs=dict(n.attrs)
            attrs["body"]=region_body(n)
            value=_rebuild(n.op,tuple(map(rewrite,n.args)),attrs,n.dtype)
        else:
            raise UnsupportedProjection
        visited[n]=value
        return value
    try:
        result=rewrite(kernel.outputs[0])
        require(bool(regions))
        return Kernel(kernel.name+"_columns",result)
    except UnsupportedProjection:
        return None


def partition_columns(kernel, schedule):
    from aks.partition import InputBinding, PartitionPlan, PartitionTask
    if (schedule.task_axis != 1 or schedule.task_shape or len(kernel.outputs) != 1 or
            len(kernel.outputs[0].shape) != 2 or not any(n.op=="loop_result" for n in kernel.nodes)):
        return None
    _, cols = kernel.outputs[0].shape
    width = schedule.task_rows or (cols+schedule.threads-1)//schedule.threads
    if not width or not cols:
        return None
    tasks, children = [], {}
    for start in range(0, cols, width):
        stop = min(cols, start+width)
        if stop-start not in children:
            children[stop-start] = project_columns(kernel,start,stop)
        child = children[stop-start]
        if child is None:
            return None
        bindings=tuple(InputBinding(n.attr("name"),n,1,start,stop) for n in kernel.inputs)
        tasks.append(PartitionTask(start,stop,child,bindings))
    return PartitionPlan(kernel,tuple(tasks),1,width,1)


def column_team(kernel, workers):
    """Amortize cooperative launch and reserve enough work per column group."""
    from aks.control_flow import loop_key
    cols = kernel.outputs[0].shape[-1]
    work, counted = 0, set()
    weights = {"add": 1, "sub": 1, "mul": 1, "div": 8}
    for node in kernel.nodes:
        if node.op != "loop_result" or loop_key(node) in counted:
            continue
        counted.add(loop_key(node))
        trips = node.args[0]
        if trips.op != "constant" or type(trips.attr("value")) is not int:
            return 1
        body = loop_region(node)
        cost = sum(weights[n.op] for n in body.nodes if n.op in weights and
                   n.dtype.value in ("f32","f64") and n.shape == (cols,))
        work += max(0,trips.attr("value")) * cols * cost
    if work < 65536:
        return 1
    limit = min(workers, cols, max(2,work//8192))
    return 1 << (limit.bit_length()-1)
