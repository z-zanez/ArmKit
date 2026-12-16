"""Forward exclusive private state through nested counted loops and updates."""

from contextlib import contextmanager
import math

from .control_flow import loop_key, loop_region
from .loop_state import state_plan, inplace_state_plan, fused_state_plan


def plan(driver, region, leaders, live, moving):
    from .nested_postlude import plan as postlude_plan
    return (terminal_plan(driver, region, leaders, live, moving)
            or postlude_plan(driver, region, leaders, live, moving))


def terminal_plan(driver, region, leaders, live, moving):
    """Require a bijective state handoff, no old-state observer and no copies.

    Inner updates must independently qualify for the existing in-place proof.
    Sharing only the owned outer snapshot leaves user inputs and loop captures
    untouched. A zero-trip inner loop simply returns that snapshot.
    """
    count = len(region.outputs)
    if (tuple(leaders) != tuple(range(count)) or set(live) != set(range(count))
            or set(moving) != set(range(count))):
        return None
    outputs = region.outputs
    if any(n.op != 'loop_result' for n in outputs):
        return None
    first = outputs[0]
    key = loop_key(first)
    if (first.attr('state_count') != count or dict(first.attrs).get('region_name') is not None
            or any(loop_key(n) != key or n.attr('output_index') != i
                   for i, n in enumerate(outputs))):
        return None
    initial = first.args[1:count + 1]
    # Scalar counters and ordering tokens keep their ordinary copy/update
    # path. Their presence need not prevent forwarding independent arrays.
    candidates = {i for i, value in enumerate(initial)
                  if value.op == 'input' and value.attr('name') == f'state_{i}'
                  and value.type == outputs[i].type and math.prod(value.shape) > 1
                  and value.dtype.value in {'f32', 'i32'}}
    if not candidates:
        return None
    inner = loop_region(first)
    inner_leaders, inner_moving = state_plan(inner, initial)
    if tuple(inner_leaders) != tuple(range(count)):
        return None
    inplace = inplace_state_plan(inner, inner_leaders, frozenset(range(count)), inner_moving)
    inplace |= frozenset(i for group in fused_state_plan(
        inner, inner_leaders, frozenset(range(count)), inner_moving) for i in group)
    if driver.region_vectorize:
        from .scatter_updates import inplace_states
        from .indexed_reuse import indexed_update_values
        inplace |= inplace_states(inner, inner_leaders, inner_moving,
                                  snapshots=indexed_update_values(inner.nodes, driver.lanes))
    eligible = candidates - (set(inner_moving) - inplace)
    # A donated initial state may appear only in its corresponding loop slot.
    # Other states can retain their own snapshots and arbitrary old-value uses.
    positions = {initial[i]: i for i in eligible}
    for node in region.nodes:
        for index, arg in enumerate(node.args):
            if arg in positions and (node.op != 'loop_result' or loop_key(node) != key
                                     or index != positions[arg] + 1):
                eligible.discard(positions[arg])
    return (key, frozenset(eligible)) if eligible else None


@contextmanager
def targets(driver, plan, current):
    previous = getattr(driver, '_nested_state_targets', None)
    driver._nested_state_targets = ((plan[0], {i: current[i] for i in plan[1]})
                                   if plan is not None else None)
    try:
        yield
    finally:
        driver._nested_state_targets = previous


def borrow(driver, key, initial, inplace, moving):
    candidate = getattr(driver, '_nested_state_targets', None)
    if candidate is None or candidate[0] != key:
        return {}
    current = candidate[1]
    if not (set(current) & set(moving)) <= inplace:
        return {}
    for i, slot in current.items():
        source = initial[i]
        if (driver.materialized.get(source) != driver.materialized.get(slot)
                or source not in driver.materialized
                or driver.materialized[source][1] != source.dtype.value
                or driver.materialized[source][0] in driver.workspace_rotations):
            return {}
    return {i: driver.materialized[slot] for i, slot in current.items()}
