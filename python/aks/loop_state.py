"""Prove equivalent loop-carried states without changing arithmetic or effects."""

import json
import math

from .integer import INTEGER_OPS
from .types import serialize_value


_POINTWISE = frozenset({
    'add', 'sub', 'mul', 'div', 'sqrt', 'abs', 'exp', 'log', 'tanh', 'cast',
    'floor', 'ceil', 'trunc', 'round_even', 'minimum', 'maximum', 'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'select',
    'logical_and', 'logical_or', 'logical_xor', 'logical_not',
}) | INTEGER_OPS
_FUSIBLE = _POINTWISE | {'input', 'constant', 'arange', 'broadcast_to'}


def _state_dependencies(region, leaders):
    dependencies = {}
    for node in region.nodes:
        if node.op == 'input' and node.attr('name').startswith('state_'):
            dependencies[node] = frozenset((leaders[int(node.attr('name')[6:])],))
        else:
            dependencies[node] = frozenset().union(*(dependencies[arg] for arg in node.args))
    return dependencies


def eager_effect_token(node):
    """Tokens whose effects are materialized before any loop-state update."""
    if node.op in {'constant', 'memory_anchor', 'assertion'}:
        return True
    if node.op == 'memory_token':
        return node.args[0].op.startswith('memory_') and node.args[0].op not in {
            'memory_token', 'memory_anchor'}
    return node.op == 'after' and all(eager_effect_token(a) for a in node.args)


def _coordinate_reads(output, dependencies, states):
    pending, seen = [output], set()
    while pending:
        node = pending.pop()
        if node in seen or not (states & dependencies[node]):
            continue
        seen.add(node)
        if node.shape != output.shape:
            return False
        if node.op == 'input':
            continue
        if node.op == 'after' and eager_effect_token(node.args[0]):
            pending.append(node.args[1])
            continue
        if node.op not in _POINTWISE and not (node.op == 'fma' and node.dtype.value == 'f64'):
            return False
        pending.extend(node.args)
    return True


def state_plan(region, initial):
    """Return representative indices and the representatives requiring updates.

    Partition refinement proves induction: initial values must be identical,
    then yielded expressions must agree under the current state partition.
    Refinement only splits classes, including mutually dependent recurrences.
    Effects and nested regions retain identity rather than structural equality.
    """
    def partition(keys):
        first = {}
        return tuple(first.setdefault(key, i) for i, key in enumerate(keys))

    classes = partition(initial)
    state_inputs = {node: int(node.attr('name')[6:]) for node in region.inputs
                    if node.op == 'input' and node.attr('name').startswith('state_')}
    attributes = {node: json.dumps(serialize_value(dict(node.attrs)), sort_keys=True)
                  for node in region.nodes}
    while True:
        values, expressions = {}, {}
        for node in region.nodes:
            if node in state_inputs:
                key = ('state', classes[state_inputs[node]], node.type)
            elif node.op.startswith('memory_') or node.op in {
                    'assertion', 'after', 'buffer_input', 'loop_result',
                    'while_result', 'conditional_result'}:
                key = ('identity', node)
            else:
                key = (node.op, node.type, tuple(values[arg] for arg in node.args), attributes[node])
            values[node] = expressions.setdefault(key, len(expressions))
        refined = partition((classes[i], values[value]) for i, value in enumerate(region.outputs))
        if refined == classes:
            break
        classes = refined
    # Passthrough state needs its initial snapshot, but no next-state slot or
    # per-iteration write. Effects elsewhere in the region are still lowered.
    moving = tuple(i for i, leader in enumerate(classes) if i == leader and
                   (region.outputs[i] not in state_inputs or
                    classes[state_inputs[region.outputs[i]]] != i))
    return classes, moving


def live_state_plan(region, leaders, observed, condition=None):
    """Keep the transitive recurrence dependencies of outputs and effects.

    Nested regions remain roots, even if their result is unused: a nested
    while can fail to terminate, and any region can contain lazy effects.
    The external kernel signature and initial-expression graph stay intact.
    """
    live = {leaders[i] for i in observed}
    if live == set(leaders):
        return frozenset(live), region.nodes
    required, pending = set(), list(live)

    def visit(roots):
        stack = list(roots)
        while stack:
            node = stack.pop()
            if node in required:
                continue
            required.add(node)
            if node.op == 'input' and node.attr('name').startswith('state_'):
                state = leaders[int(node.attr('name')[6:])]
                if state not in live:
                    live.add(state)
                    pending.append(state)
            stack.extend(node.args)

    visit(node for node in region.nodes if node.op.startswith('memory_') or node.op in {
        'assertion', 'after', 'loop_result', 'while_result', 'conditional_result'})
    if condition is not None:
        visit(condition.outputs)
    while pending:
        visit((region.outputs[pending.pop()],))
    return frozenset(live), tuple(node for node in region.nodes if node in required)


def inplace_state_plan(region, leaders, live, moving):
    """Find private array states whose next value can overwrite their snapshot.

    Self reads must preserve coordinates through pointwise operations. Eager
    effect tokens have already consumed their old-state dependencies. No other
    live state update may use the old snapshot, even through a coalesced alias.
    Scalar promotion and widened storage conversions keep their existing paths.
    """
    dependencies = _state_dependencies(region, leaders)
    result = []
    for state in moving:
        output = region.outputs[state]
        if math.prod(output.shape) <= 1 or output.dtype.value not in {'f32', 'f64', 'i32'}:
            continue
        if any(state in dependencies[region.outputs[other]] for other in live if other != state):
            continue
        if _coordinate_reads(output, dependencies, {state}):
            result.append(state)
    return frozenset(result)


def fused_state_plan(region, leaders, live, moving):
    """Group closed, coordinate-local state recurrences for read-all/write-all.

    Connected components cannot be split arbitrarily without losing old values. Keep at
    most four results live per coordinate; larger components retain snapshots.
    Scalar controls and incompatible storage stay outside this transform.
    """
    eligible = {i for i in moving if math.prod(region.outputs[i].shape) > 1
                and region.outputs[i].dtype.value in {'f32', 'f64', 'i32'}}
    if len(eligible) < 2:
        return ()
    dependencies = _state_dependencies(region, leaders)
    neighbors = {i: set() for i in eligible}
    for state in eligible:
        for other in (dependencies[region.outputs[state]] & eligible) - {state}:
            neighbors[state].add(other)
            neighbors[other].add(state)
    pending, groups = set(eligible), []
    while pending:
        stack, component = [min(pending)], set()
        while stack:
            state = stack.pop()
            if state in component:
                continue
            component.add(state)
            stack.extend(neighbors[state] - component)
        pending -= component
        if not 2 <= len(component) <= 4:
            continue
        group = tuple(sorted(component))
        outputs = tuple(region.outputs[i] for i in group)
        if any(output.type != outputs[0].type for output in outputs[1:]):
            continue
        if any(dependencies[region.outputs[i]] & component for i in live - component):
            continue
        if not all(_coordinate_reads(output, dependencies, component) for output in outputs):
            continue
        # Merging traversals must not move effects or lazy region evaluation.
        stack, seen, pure = list(outputs), set(), True
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            if node.op not in _FUSIBLE:
                pure = False
                break
            stack.extend(node.args)
        if pure:
            groups.append(group)
    return tuple(groups)


def independent_double_groups(lowerer, region, moving, following, inplace, groups):
    """Fuse adjacent private in-place updates which recompute a common lane value."""
    claimed = {i for group in groups for i in group}
    pending, shared, groups_out = [], set(), []

    def flush():
        if len(pending) > 1:
            groups_out.append(tuple(pending))
        pending.clear()
        shared.clear()

    for i in moving:
        output = region.outputs[i]
        if (i in claimed or i not in inplace or output.dtype.value != 'f64' or len(output.shape) != 1
                or output.shape[0] % 2 or output.shape[0] > 16):
            flush()
            continue
        terms, stack, seen = set(), [output], set()
        while stack:
            n = stack.pop()
            if n in seen or n in lowerer.region_values or n in lowerer.materialized:
                continue
            seen.add(n)
            if n.op == 'after' and lowerer.completed_capture_effect(n.args[0]):
                stack.append(n.args[1])
            elif n.op in _FUSIBLE or n.op == 'fma':
                if n.shape and n.op in {'mul', 'add', 'sub', 'div', 'select'}:
                    terms.add(n)
                stack.extend(n.args)
            else:
                terms.clear()
                break
        if pending and (len(pending) >= 4 or (len(pending) + 1) * output.shape[0] // 2 > 16
                        or region.outputs[pending[0]].type != output.type
                        or not shared.intersection(terms)):
            flush()
        if terms:
            slot = lowerer.materialized[following[i]][0]
            if any(slot == lowerer.materialized[following[j]][0] for j in pending):
                flush()
            pending.append(i)
            shared.update(terms)
    flush()
    return groups_out


def deferred_state_groups(region, moving, following, inplace, materialized):
    """Share pure updates into distinct next-state arrays after materialization.

    Unlike in-place fusion, old states remain intact for every consumer. Use
    the ordinary output planner's profitability and live-register limits.
    """
    from .output_fusion import output_groups
    result, run = [], []

    def flush():
        for group in output_groups(tuple(region.outputs[i] for i in run), materialized):
            if len(group) < 2:
                continue
            indices = tuple(run[i] for i, _ in group)
            destinations = {materialized[following[i]][0] for i in indices}
            if len(destinations) != len(indices):
                continue
            # A forwarded branch/epilogue may already occupy a next-state slot.
            # Do not merge an update that reads another destination's old value.
            pending, seen, reads = [output for _, output in group], set(), set()
            while pending:
                node = pending.pop()
                if node in seen:
                    continue
                seen.add(node)
                if node in materialized:
                    reads.add(materialized[node][0])
                else:
                    pending.extend(node.args)
            if not destinations.intersection(reads):
                result.append(indices)
        run.clear()

    for i in moving:
        output = region.outputs[i]
        if (i in inplace or output.dtype.value != 'f32' or math.prod(output.shape) <= 1
                or materialized[following[i]][1] != 'f32'):
            flush()
        else:
            run.append(i)
    flush()
    return tuple(result)
