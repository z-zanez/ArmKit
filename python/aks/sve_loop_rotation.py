"""Prefer pointer rotation for substantial non-in-place vector loop states."""
from dataclasses import replace
import math

from .control_flow import regions
from .loop_state import state_plan, inplace_state_plan, fused_state_plan


def select_schedule(kernel, schedule, target):
    if schedule.matrix_engine != 'sve' or schedule.state_rotation or not target.sve_bits:
        return schedule
    pending, seen, profitable = [kernel], set(), False
    while pending:
        graph = pending.pop()
        for node in graph.nodes:
            if node.op not in {'loop_result', 'while_result', 'conditional_result'}:
                continue
            key = (node.op, node.args, tuple((k, v) for k, v in node.attrs if k != 'output_index'))
            if key in seen:
                continue
            seen.add(key)
            children = dict(regions(node))
            pending.extend(children.values())
            if node.op == 'conditional_result':
                continue
            count = node.attr('state_count')
            initial = node.args[1:count + 1] if node.op == 'loop_result' else node.args[:count]
            body = children['body']
            leaders, moving = state_plan(body, initial)
            live = frozenset(leaders)
            inplace = inplace_state_plan(body, leaders, live, moving)
            inplace |= frozenset(i for group in fused_state_plan(body, leaders, live, moving) for i in group)
            copied = [body.outputs[i] for i in moving if i not in inplace and body.outputs[i].shape]
            if not copied:
                continue
            if any(type(d) is not int for value in copied for d in value.shape):
                return schedule
            copied = [value for value in copied if math.prod(value.shape) > 1]
            if not copied:
                continue
            if node.op == 'loop_result' and node.args[0].op == 'constant' and node.args[0].attr('value') <= 1:
                return schedule
            size = sum(math.prod(value.shape) * (8 if value.dtype.value == 'f64' else 4) for value in copied)
            # One schedule governs all regions. Avoid enabling pointer swaps
            # for a small copied recurrence merely because a sibling is large.
            if size < 8 * (target.sve_bits // 8):
                return schedule
            profitable = True
    return replace(schedule, state_rotation=True) if profitable else schedule
