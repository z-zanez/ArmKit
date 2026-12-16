"""Fuse disjoint lane-wise updates of private loop states."""
from .seed_window import lane_affine


def lower(driver, region, current, trips, bound):
    from .lowering import Instruction

    if type(trips) is not int or not 0 < trips < 2**31:
        return None
    outputs = region.outputs
    if not outputs or any(n.op != "scatter" or n.attr("reduction") != "replace" for n in outputs):
        return None
    shape = outputs[0].args[1].shape
    if len(shape) != 1 or shape[0] <= 1:
        return None
    width = shape[0]
    states = set(current)
    storage = [driver.materialized[s] for s in current]
    if len(set(storage)) != len(storage) or any(s[0] in driver.workspace_rotations for s in storage):
        return None

    affine = lane_affine(width, trips)
    forms = {}
    def proven(index, size):
        form = affine(index)
        if index.shape != shape or not form:
            return False
        step, lane, offset = form
        if lane != 1 or step % width or offset % width:
            return False
        end = offset + (trips - 1) * step
        if min(offset, end) < 0 or max(offset, end) + width > size:
            return False
        forms[index] = form
        return True

    reads = {}
    allowed = set()
    def expression(node):
        if node in allowed:
            return True
        if node.op == "gather":
            base, index, mask, fill = node.args
            if (len(base.shape) != 1 or mask.op != "constant" or mask.attr("value") is not True
                    or fill.op != "constant" or not proven(index, base.shape[0])):
                return False
            source = base
            while source.op == "reshape":
                source = source.args[0]
            if source.op != "input" or source not in driver.materialized:
                return False
            slot = driver.materialized[source]
            if source not in states and slot in storage:
                return False
            if (source in driver.region_values or base in driver.region_values or
                    source in driver.filling_materialized or base in driver.filling_materialized):
                return False
            reads[node] = (base, index)
        elif node.op in ("add", "sub", "mul", "div"):
            if node.dtype.value not in ("f32", "f64") or any(
                    a.dtype != node.dtype or not expression(a) for a in node.args):
                return False
        elif node.op != "constant" or node.shape:
            return False
        allowed.add(node)
        return True

    for output, state in zip(outputs, current):
        base, index, value, mask = output.args
        if (base != state or output.dtype.value not in ("f32", "f64") or len(base.shape) != 1
                or mask.op != "constant" or mask.attr("value") is not True
                or not proven(index, base.shape[0]) or not expression(value)):
            return None
    if any(n.op not in {"input","reshape","arange","constant","add","sub","mul",
                        "div","gather","scatter"} for n in region.semantic_nodes):
        return None

    # Each destination and each source address has the current lane's residue.
    # Compute every result for that lane before changing any of its states.
    outer, inner = [], []
    iteration, lane = driver.value("i64"), driver.value("i64")
    addresses = {}
    for step, _, offset in dict.fromkeys(forms.values()):
        row = driver.emit(outer, "mul", "i64", iteration, driver.const(outer, step))
        start = driver.emit(outer, "add", "i64", row, driver.const(outer, offset))
        addresses[step, 1, offset] = driver.emit(inner, "add", "i64", start, lane)
    values = {}
    def emit(node):
        if node not in values:
            if node in reads:
                base, index = reads[node]
                value = driver.expression(base, (addresses[forms[index]],), inner, {})
            elif node.op == "constant":
                value = driver.const(inner, node.attr("value"), node.dtype.value)
            else:
                value = driver.emit(inner, node.op, node.dtype.value, *(emit(a) for a in node.args))
            values[node] = value
        return values[node]
    results = [emit(out.args[2]) for out in outputs]
    for state, out, value in zip(current, outputs, results):
        driver.materialized_store(state, (addresses[forms[out.args[1]]],), value, inner)
    outer.append(Instruction("for", attrs={"iv":lane, "extent":width}, body=inner))
    return [Instruction("workspace_touch", attrs={"buffers":tuple(s[0] for s in storage)}),
            Instruction("for", attrs={"iv":iteration, "extent":bound}, body=outer)]
