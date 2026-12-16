"""Prove bit-preserving shared preparations below lazy conditionals."""

from dataclasses import replace
import math

from .access import input_accesses
from .control_flow import conditional_key, loop_key, loop_region, regions
from .grid_intervals import Bounds, evaluate
from .ir import Kernel
from .masked_bounds import in_bounds


_CONTROL = {'loop_result', 'conditional_result', 'while_result'}
_BIT_PRESERVING = {'constant', 'buffer_input', 'memory_read', 'after',
                   'reshape', 'transpose', 'index', 'broadcast_to'}


def _floating(node):
    return node.dtype.value.startswith('f') or node.dtype.value == 'bf16'


def _contexts(kernel):
    """Map outer captures while retaining each consumer's serialized scope."""
    leaders, contexts = [], []

    def collect(graph, incoming):
        cache = dict(incoming)

        def normalize(node):
            if node not in cache:
                cache[node] = (replace(node, args=tuple(normalize(a) for a in node.args))
                               if node.args else node)
            return cache[node]

        seen = set()
        for node in graph.nodes:
            if node.op == 'loop_result':
                key = 'loop', loop_key(node)
                if key in seen:
                    continue
                seen.add(key)
                if any(n.op in _CONTROL for n in loop_region(node).semantic_nodes):
                    raise ValueError('nested control inside a conditional shared-read loop')
                leaders.append(normalize(node))
            elif node.op == 'conditional_result':
                key = 'conditional', conditional_key(node)
                if key in seen:
                    continue
                seen.add(key)
                actual = tuple(normalize(a) for a in node.args[1:])
                for _, branch in regions(node):
                    bindings = {p: actual[int(p.attr('name').split('_')[-1])]
                                for p in branch.inputs}
                    collect(branch, bindings)
        contexts.append((graph, normalize))

    collect(kernel, {})
    return leaders, contexts


def plan(kernel, grid, *, diagnostics=None, floating=False, converted=True):
    """Speculate copies only after proving all accesses safe on either branch.

    Conditions and arithmetic retain their original lazy execution. The
    preparations copy immutable bits; they cannot introduce floating-point
    operations, bounds failures, mutable reads, or ordered external effects.
    """
    from .grid_shared_packing import _plan_loop

    def decline(reason):
        if diagnostics is not None:
            diagnostics.append(reason)
        return ()

    if any(a.read and a.write for a in input_accesses(kernel)):
        return decline('mutable input below a conditional')
    if any(n.op in {'assertion', 'while_result'} or n.op.startswith('atomic_')
           for n in kernel.semantic_nodes):
        return decline('failing or ordered conditional effects')
    try:
        leaders, contexts = _contexts(kernel)
    except (ValueError, KeyError, IndexError) as error:
        return decline(str(error))
    if (not 1 <= len(leaders) <= 8
            or len({n.attr('body') for n in leaders}) != len(leaders)):
        return decline('ambiguous or excessive conditional loop scopes')
    env = {n: Bounds(0, grid[int(n.attr('name').rsplit('_', 1)[1])] - 1)
           for n in kernel.inputs if n.attr('name').startswith('_aks_grid_id_')}

    def span(node):
        if node in env:
            return env[node]
        if node.op == 'axis_extent':
            size = node.args[0].shape[node.attr('axis')]
            return Bounds(size, size) if type(size) is int else None
        return evaluate(node, [span(a) for a in node.args])

    # _plan_loop checks loop-local accesses. Check direct accesses in every
    # enclosing region too, including branches that perform no packed reads.
    for graph, normalize in contexts:
        for node in graph.nodes:
            if node.op in {'floor_div', 'modulo'}:
                divisor = span(normalize(node.args[1]))
                if divisor is None or divisor.low <= 0 <= divisor.high:
                    return decline('unproved conditional root division')
            if node.op not in {'memory_read', 'memory_write'}:
                continue
            source, index, mask = (normalize(node.args[i]) for i in (1, 2, -2))
            if (source.op != 'buffer_input'
                    or not in_bounds(index, mask, math.prod(source.shape), bindings=env)):
                return decline('unproved conditional root reference bounds')

    records = []
    for leader in leaders:
        notes = []
        selected = _plan_loop(Kernel('conditional_shared_context', leader), grid, leader,
                              diagnostics=notes, floating=floating, converted=converted)
        if notes:
            if diagnostics is not None:
                diagnostics.extend(notes)
            return ()
        for record in selected:
            for node in Kernel('conditional_shared_value', record.value).nodes:
                if (node.op not in _BIT_PRESERVING
                        and (_floating(node) or any(_floating(a) for a in node.args))):
                    return decline('floating operation in speculative preparation')
            records.append(record)
    return tuple(records)
