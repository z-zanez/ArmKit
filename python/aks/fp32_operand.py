"""Evaluate closed FP32 producers directly into a contiguous matrix layout."""
from dataclasses import replace
import math


_ELEMENTWISE = {'add', 'sub', 'mul', 'div', 'fma', 'abs', 'sqrt', 'exp', 'log',
                'tanh', 'sin', 'cos', 'floor', 'ceil', 'trunc', 'round_even'}


def left_cache(driver, operand):
    """Retain one prepared left value across adjacent matrix consumers."""
    key = operand
    while key.op == 'after' and driver.completed_capture_effect(key.args[0]):
        key = key.args[1]
    cache = driver.retained_fp32_left
    if key not in cache:
        cache.clear()
    if (operand.dtype.value != 'f32' or driver.block_plan is not None
            and driver.block_plan.policy.reuse == 'none'):
        cache.clear()
        return key, {}
    return key, cache


def eligible(driver, product):
    operand = product.args[0]
    if (not driver.region_vectorize or driver.resident_matrices
            or operand.dtype.value != 'f32' or len(operand.shape) != 2
            or min(operand.shape) <= 1 or operand in driver.materialized
            or operand in driver.packing_once or product.args[1] is operand):
        return False
    internal, visited = set(), {}
    computed, contiguous = False, False

    def visit(node, axis):
        nonlocal computed, contiguous
        if axis >= 0 and node.shape[axis] == 1:
            axis = -1
        key = node, axis
        if key in visited:
            return visited[key]
        if len(visited) >= 128 or node.dtype.value != 'f32':
            return False
        visited[key] = False
        if node in driver.filling_materialized:
            return False
        if node in driver.materialized:
            if driver.materialized[node][1] != 'f32':
                return False
            good = axis < 0 or math.prod(node.shape[axis+1:]) == 1
            contiguous |= good and axis >= 0
        elif node in driver.region_values or node.op == 'constant':
            good = True
        elif node.op == 'after':
            good = driver.completed_capture_effect(node.args[0]) and visit(node.args[1], axis)
            if node.args[1] in internal: internal.add(node)
        elif node.op == 'transpose':
            good = visit(node.args[0], node.attr('axes')[axis] if axis >= 0 else -1)
            if node.args[0] in internal: internal.add(node)
        elif node.op == 'reshape':
            from .sve_reduction import unit_reshape_axes
            axes = unit_reshape_axes(node.args[0].shape, node.shape)
            good = axes is not None and visit(node.args[0],
                next((a for a,b in axes.items() if b == axis), -1))
            if node.args[0] in internal: internal.add(node)
        elif node.op in _ELEMENTWISE | {'broadcast_to'}:
            computed |= node.op in _ELEMENTWISE
            good = all(visit(arg, axis-len(node.shape)+len(arg.shape)
                             if axis >= len(node.shape)-len(arg.shape) else -1) for arg in node.args)
            if node.op in _ELEMENTWISE or any(arg in internal for arg in node.args):
                internal.add(node)
        else:
            good = False
        visited[key] = good
        return good

    if not visit(operand, 0) or not computed or not contiguous:
        return False
    # Snapshot-only views can be shared; computed producers keep closed users.
    return all(node not in driver.packing_outputs and
               driver.packing_consumers.get(node, set()) <= internal | {product}
               for node in internal)


def prepare(driver, product):
    if not eligible(driver, product):
        return None
    physical = product.args[0].T
    if physical in driver.materialized:
        return None
    driver.reserve_materialized(physical)
    body = driver.copy_to_materialized(replace(physical), physical)
    return body, driver.materialized[physical][0]
