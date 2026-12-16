"""Bound costly broadcast reuse to one complete private output scan."""

from dataclasses import replace
import math

from .consumer_materialization import _POINTWISE
from .integer import INTEGER_OPS


_EAGER = _POINTWISE | INTEGER_OPS | {'broadcast_to'}


def select(driver, root, destination):
    # Do not speculate math for empty domains, scalar lowering, partial reads,
    # public memory effects, or a source that is still being produced.
    total = math.prod(root.shape)
    if (not driver.region_vectorize or root.dtype.value != 'f32'
            or root.shape != destination.shape or total < driver.lanes * 2):
        return ()
    from .region_epilogue import retain_broadcast
    target = driver.materialized[destination][0]
    stable = {}

    def available(node, allow_target=False):
        key = node, allow_target
        if key in stable:
            return stable[key]
        stable[key] = False
        if len(stable) > 256 or node in driver.filling_materialized:
            return False
        if node in driver.materialized:
            result = allow_target or driver.materialized[node][0] != target
        elif node in driver.region_values or node.op in {'constant', 'arange'}:
            result = True
        elif node.op == 'after':
            result = (driver.completed_capture_effect(node.args[0])
                      and available(node.args[1], allow_target))
        elif node.op == 'gather':
            source = node.args[0]
            while source not in driver.materialized:
                if source.op == 'reshape':
                    source = source.args[0]
                elif source.op == 'after' and driver.completed_capture_effect(source.args[0]):
                    source = source.args[1]
                else:
                    break
            result = (source in driver.materialized and available(source, allow_target)
                      and all(available(a, allow_target) for a in node.args[1:]))
        elif node.op in _EAGER | {'reshape', 'transpose', 'index'}:
            result = all(available(a, allow_target) for a in node.args)
        else:
            result = False
        stable[key] = result
        return result

    # A completed candidate alone is not enough: an earlier sibling may carry
    # an unfinished assertion/write. Do not move FP work before that effect.
    if not available(root, allow_target=True):
        return ()
    pending, seen, selected = [root], set(), []
    remaining = min(total * 4, 4096)
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if len(seen) > 128:
            return ()
        if node in driver.materialized or node in driver.region_values or node in selected:
            continue
        size = math.prod(node.shape)
        allocation = (size * 4 + 63) // 64 * 64
        if node.op in {'reshape', 'transpose'}:
            candidate = node
            while candidate.op in {'reshape', 'transpose', 'after'}:
                if candidate.op == 'after':
                    if not driver.completed_capture_effect(candidate.args[0]):
                        break
                    candidate = candidate.args[1]
                else:
                    candidate = candidate.args[0]
            # Bijective views preserve complete demand. Cache the original
            # math axes, but prove broadcasting using the consumer's view.
            if (candidate not in driver.materialized and candidate not in selected
                    and candidate not in driver.region_values
                    and math.prod(candidate.shape) == size
                    and retain_broadcast(candidate, root.shape, driver.lanes, value_shape=node.shape)
                    and size <= total // 2 and allocation <= remaining and available(candidate)):
                selected.append(candidate)
                remaining -= allocation
                continue
        if (retain_broadcast(node, root.shape, driver.lanes)
                and size <= total // 2 and allocation <= remaining and available(node)):
            selected.append(node)
            remaining -= allocation
        elif node.op == 'after' and driver.completed_capture_effect(node.args[0]):
            pending.append(node.args[1])
        elif node.op in _EAGER:
            pending.extend(node.args)
        # Partial indexing and control-flow boundaries do not establish
        # complete demand. Views are eligible only for the bijective case above.
    return tuple(selected)


def lower_copy(driver, source, destination, copy):
    selected = select(driver, source, destination)
    if not selected:
        return copy(source, destination)
    allocated, prefix = [], []
    try:
        for node in selected:
            driver.reserve_materialized(node)
            allocated.append(node)
            prefix.extend(copy(replace(node), node))
        return prefix + copy(source, destination)
    finally:
        # Never let a cache escape this scan into another loop iteration or a
        # different predicate/control-flow region. Workspace liveness owns reuse.
        for node in allocated:
            driver.materialized.pop(node, None)
