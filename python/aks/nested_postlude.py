"""Forward exclusive array state through a nested loop and a final scatter."""
import math

from .control_flow import loop_key, loop_region
from .loop_state import state_plan, inplace_state_plan, fused_state_plan
from .scatter_updates import unview, inplace_states
from .indexed_reuse import indexed_update_values


def exclusive_view(region, state):
    update = unview(region.outputs[state])
    value = update.args[0]
    chain, allowed = {value}, {(update, 0)}
    while value.op in {'after', 'reshape'}:
        position = len(value.args) - 1
        allowed.add((value, position))
        value = value.args[position]
        chain.add(value)
    if any(output in chain for i, output in enumerate(region.outputs) if i != state):
        return False
    for node in region.nodes:
        for index, operand in enumerate(node.args):
            if operand not in chain or (node, index) in allowed:
                continue
            # Ordering tokens require completion, not a copy of the old value.
            if node.op == 'memory_token' and index == 0:
                continue
            return False
    return True


def plan(driver, region, leaders, live, moving):
    count = len(region.outputs)
    if tuple(leaders) != tuple(range(count)):
        return None
    candidates = {}
    for i, output in enumerate(region.outputs):
        update = unview(output)
        if i not in live or i not in moving or update.op != 'scatter':
            continue
        source = unview(update.args[0])
        if (source.op != 'loop_result' or source.attr('output_index') != i
                or source.type != output.type or math.prod(output.shape) <= 1
                or output.dtype.value not in {'f32', 'i32'}):
            continue
        candidates[i] = source
    if not candidates:
        return None
    first = next(iter(candidates.values()))
    key, inner_count = loop_key(first), first.attr('state_count')
    if dict(first.attrs).get('region_name') is not None:
        return None
    initial = first.args[1:inner_count + 1]
    eligible = {i for i, node in candidates.items() if loop_key(node) == key
                and i < inner_count and initial[i].op == 'input'
                and initial[i].attr('name') == f'state_{i}'
                and initial[i].type == region.outputs[i].type
                and exclusive_view(region, i)}
    if not eligible:
        return None
    inner = loop_region(first)
    inner_leaders, inner_moving = state_plan(inner, initial)
    if tuple(inner_leaders) != tuple(range(inner_count)):
        return None
    inner_live = frozenset(range(inner_count))
    inplace = inplace_state_plan(inner, inner_leaders, inner_live, inner_moving)
    inplace |= frozenset(i for group in fused_state_plan(
        inner, inner_leaders, inner_live, inner_moving) for i in group)
    if driver.region_vectorize:
        inplace |= inplace_states(inner, inner_leaders, inner_moving,
            snapshots=indexed_update_values(inner.nodes, driver.lanes))
    eligible -= set(inner_moving) - inplace
    # An initial state may only enter this loop at its corresponding position.
    positions = {initial[i]: i for i in eligible}
    for node in region.nodes:
        for index, arg in enumerate(node.args):
            if arg in positions and (node.op != 'loop_result' or loop_key(node) != key
                                     or index != positions[arg] + 1):
                eligible.discard(positions[arg])
    return (key, frozenset(eligible)) if eligible else None
