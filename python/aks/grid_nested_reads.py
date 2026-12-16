"""Prove immutable shared preparations within nested counted-loop scopes."""
from dataclasses import replace
import math

from .access import input_accesses
from .control_flow import loop_key, loop_region
from .grid_conditional_reads import _BIT_PRESERVING, _floating
from .grid_intervals import Bounds, evaluate
from .ir import Kernel, input_tensor
from .masked_bounds import in_bounds


def plan(kernel, grid, *, diagnostics=None, floating=False, converted=True):
    """Hoist bit-preserving reads independent of every enclosing loop state.

    Leaf scopes retain their serialized identities for consumer lowering.
    Enclosing captures are normalized only for address and dependency proofs;
    no enclosing iteration or carried value may enter shared preparation.
    """
    from .grid_shared_packing import _plan_loop

    def decline(reason):
        if diagnostics is not None:
            diagnostics.append(reason)
        return ()

    if any(a.read and a.write for a in input_accesses(kernel)):
        return decline('mutable input')
    if any(n.op in {'assertion', 'while_result', 'conditional_result'} or n.op.startswith('atomic_')
           for n in kernel.semantic_nodes):
        return decline('ordered or conditional effects')
    env = {n: Bounds(0, grid[int(n.attr('name').rsplit('_', 1)[1])]-1)
           for n in kernel.inputs if n.attr('name').startswith('_aks_grid_id_')}
    contexts, leaves = [], []
    serial = 0

    def span(node):
        if node in env:
            return env[node]
        if node.op == 'after':
            return span(node.args[1])
        if node.op == 'axis_extent':
            size = node.args[0].shape[node.attr('axis')]
            return Bounds(size, size) if type(size) is int else None
        return evaluate(node, [span(a) for a in node.args])

    def collect(graph, incoming):
        nonlocal serial
        cache = dict(incoming)

        def normalize(node):
            if node not in cache:
                cache[node] = replace(node, args=tuple(normalize(a) for a in node.args)) if node.args else node
            return cache[node]

        contexts.append((graph, normalize))
        leaders = {loop_key(n): n for n in graph.nodes if n.op == 'loop_result'}
        for leader in leaders.values():
            count = span(normalize(leader.args[0]))
            if count is None or count.low < 0 or count.high <= 0 or count.high > 4096:
                raise ValueError('unproved enclosing trip count')
            body = loop_region(leader)
            observed = tuple(n.attr('output_index') for n in graph.nodes
                             if n.op == 'loop_result' and loop_key(n) == loop_key(leader))
            if not any(n.op == 'loop_result' for n in body.nodes):
                leaves.append((normalize(leader), observed))
            serial += 1
            captures = {f'capture_{i}': normalize(n)
                        for i, n in enumerate(leader.args[leader.attr('state_count')+1:])}
            bindings = {}
            for parameter in body.inputs:
                name = parameter.attr('name')
                if name in captures:
                    bindings[parameter] = captures[name]
                else:
                    value = input_tensor(f'_aks_enclosing_{serial}_{name}', parameter.shape, parameter.dtype)
                    bindings[parameter] = value
                    if name == 'iteration':
                        env[value] = Bounds(0, max(0, count.high-1))
            collect(body, bindings)

    try:
        collect(kernel, {})
    except (ValueError, KeyError, IndexError) as error:
        return decline(str(error))
    if not leaves or len(leaves) > 8 or len({n.attr('body') for n, _ in leaves}) != len(leaves):
        return decline('ambiguous or excessive scopes')
    for graph, normalize in contexts:
        for node in graph.nodes:
            if node.op in {'floor_div', 'modulo'}:
                divisor = span(normalize(node.args[1]))
                if divisor is None or divisor.low <= 0 <= divisor.high:
                    return decline('unproved enclosing division')
            if node.op not in {'memory_read', 'memory_write'}:
                continue
            source, index, mask = (normalize(node.args[i]) for i in (1, 2, -2))
            if source.op != 'buffer_input' or not in_bounds(index, mask, math.prod(source.shape), bindings=env):
                return decline(('unproved enclosing access', node.op, source.op))
    records = []
    for leader, observed in leaves:
        notes = []
        selected = _plan_loop(Kernel('nested_read_context', leader), grid, leader,
                             diagnostics=notes, floating=floating, observed=observed, converted=converted)
        if notes:
            return decline(notes)
        for record in selected:
            graph = Kernel('nested_shared_value', record.value)
            if any(n.attr('name').startswith('_aks_enclosing_') for n in graph.inputs):
                continue
            if any(n.op not in _BIT_PRESERVING and (_floating(n) or any(_floating(a) for a in n.args))
                   for n in graph.nodes):
                return decline('floating operation in speculative preparation')
            records.append(record)
    return tuple(records)
