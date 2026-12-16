"""Separate mask-obstructing tail iterations when the removed work amortizes it."""
from dataclasses import replace
import math

from .block_ir import effect
from .assertions import after
from .bounded_selects import simplify
from .control_flow import _canonical_region, for_loop, loop_key, loop_region
from .grid_intervals import Bounds, domain, evaluate
from .ir import Kernel, as_tensor


def _instantiate(region, offset, count):
    def emit(iteration, *parameters):
        values = {'iteration': iteration + offset}
        values.update((f'state_{i}', n) for i, n in enumerate(parameters[:count]))
        values.update((f'capture_{i}', n) for i, n in enumerate(parameters[count:]))
        mapping = {}
        for node in region.nodes:
            if node.op in {'input', 'buffer_input'}:
                mapping[node] = values[node.attr('name')]
            else:
                mapping[node] = replace(node, args=tuple(mapping[a] for a in node.args))
        return tuple(mapping[n] for n in region.outputs)
    return emit


def _loop_nodes(region):
    seen = set()
    for node in region.nodes:
        if node.op != 'loop_result':
            yield node
            continue
        key = loop_key(node)
        if key not in seen:
            seen.add(key)
            yield from _loop_nodes(loop_region(node))


def _mask_work(region):
    return sum(math.prod(n.shape) for n in _loop_nodes(region) if n.op == 'select')


def peel(kernel, bindings=None):
    public = bindings is None
    bindings = {} if bindings is None else bindings
    mapping, spans, loops = {}, {}, {}
    for node in kernel.nodes:
        args = tuple(mapping[a] for a in node.args)
        current = node if all(a is b for a, b in zip(args, node.args)) else replace(node, args=args)
        if node.op == 'loop_result':
            key = loop_key(current)
            if key not in loops:
                body = loop_region(current)
                count = node.attr('state_count')
                trips = spans[node.args[0]]
                env = {f'capture_{i}': spans[n] for i, n in enumerate(node.args[count+1:])}
                if trips is not None and 0 < trips.high < 2**31:
                    env['iteration'] = Bounds(0, trips.high-1)
                nested = peel(body, env)
                prefix = None
                if (trips is not None and trips.low == trips.high and 2 <= trips.high < 2**31
                        and 'region_name' not in dict(current.attrs)
                        and any(n.op in {'matmul', 'batched_matmul'} for n in _loop_nodes(nested))
                        and not any(effect(n) in {'region', 'write', 'assert'} for n in _loop_nodes(nested))):
                    full = simplify(nested, env)
                    interior = simplify(nested, {**env, 'iteration': Bounds(0, trips.high-2)})
                    # Two bodies cost code and state handoff. Require substantial
                    # eliminated lane work, independent of model names or shapes.
                    if (_mask_work(full)-_mask_work(interior))*(trips.high-1) >= 65536:
                        prefix = interior
                if prefix is not None:
                    captures = args[count+1:]
                    prefix_trips = after(args[0], as_tensor(trips.high-1, 'i32'))
                    initial = for_loop(prefix_trips, args[1:count+1],
                        _instantiate(prefix, 0, count), captures=captures)
                    loops[key] = for_loop(1, initial, _instantiate(nested, trips.high-1, count),
                                          captures=captures)
                elif nested is not body:
                    attrs = {**dict(current.attrs), 'body': _canonical_region(nested, current.attr('body'))}
                    source = current.source.with_regions((('body', nested),))
                    loops[key] = tuple(replace(current, type=args[i+1].type,
                        attrs=tuple({**attrs, 'output_index': i}.items()), source=source) for i in range(count))
                else:
                    loops[key] = None
            if loops[key] is not None:
                current = loops[key][node.attr('output_index')]
        if node.op in {'input', 'buffer_input'}:
            span = bindings.get(node.attr('name'), domain(node.dtype))
        elif node.op == 'axis_extent':
            size = node.args[0].shape[node.attr('axis')]
            span = Bounds(size, size) if type(size) is int else None
        elif node.op == 'after':
            span = spans[node.args[1]]
        else:
            span = evaluate(node, [spans[a] for a in node.args])
        mapping[node], spans[node] = current, span
    if all(mapping[n] is n for n in kernel.nodes):
        return kernel
    result = Kernel(kernel.name, tuple(mapping[n] for n in kernel.outputs), locations=kernel.locations)
    if public and (len(result.inputs) != len(kernel.inputs)
                   or any(a is not b for a, b in zip(result.inputs, kernel.inputs))):
        return kernel
    return result
