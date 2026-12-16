"""Recognize fully overwritten prefixes/suffixes of private one-dimensional loop states."""
from math import prod


def seed_prefix(region, state, trips):
    if type(trips) is not int or not 0 < trips < 2**31:
        return None
    update = region.outputs[state]
    if update.op != "scatter" or update.attr("reduction") != "replace":
        return None
    base, indices, values, mask = update.args
    if (base.op != "input" or base.attr("name") != f"state_{state}"
            or len(base.shape) != 1 or len(indices.shape) != 1
            or mask.op != "constant" or mask.attr("value") is not True):
        return None
    width, size = indices.shape[0], base.shape[0]
    if width <= 0 or trips * width > size or size >= 2**31:
        return None
    affine = lane_affine(width, trips)
    first = size - trips*width
    if affine(indices) != (width,1,first):
        return None
    if any(value == base for value in region.outputs):
        return None
    for consumer in region.nodes:
        if base not in consumer.args:
            continue
        if consumer == update and base not in consumer.args[1:]:
            continue
        if consumer.op != "gather" or consumer.args[0] != base or base in consumer.args[1:]:
            return None
        address=affine(consumer.args[1])
        if (consumer.args[1].shape != (width,) or address is None
                or address[:2] != (width,1) or not 0 <= address[2] <= first-width):
            return None
    return first


def lane_affine(width, trips):
    """Return the checked i32 form over the iteration and lane domain."""
    memo = {}
    def affine(n):
        if n in memo:
            return memo[n]
        form = None
        if n.dtype.value == "i32":
            if n.op == "input" and n.attr("name") == "iteration":
                form = (1,0,0)
            elif n.op == "constant" and not n.shape:
                form = (0,0,n.attr("value"))
            elif n.op == "arange" and n.shape == (width,):
                form = (0,n.attr("step"),n.attr("start"))
            elif n.op in ("add","sub","mul"):
                a,b = (affine(v) for v in n.args)
                if a is not None and b is not None:
                    if n.op == "mul":
                        if a[:2] == (0,0):
                            form = tuple(v*a[2] for v in b)
                        elif b[:2] == (0,0):
                            form = tuple(v*b[2] for v in a)
                    else:
                        sign = 1 if n.op == "add" else -1
                        form = tuple(x+sign*y for x,y in zip(a,b))
        if form is not None:
            t,l,c = form
            corners=[c+t*i+l*j for i in (0,trips-1) for j in (0,width-1)]
            if min(corners)<-2**31 or max(corners)>=2**31:
                form=None
        memo[n]=form
        return form
    return affine
