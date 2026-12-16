"""Eliminate literal masking branches proved redundant over bounded loops."""
from dataclasses import replace

from .assertions import after
from .control_flow import _canonical_region, loop_key, loop_region
from .grid_intervals import Bounds, domain, evaluate
from .ir import Kernel

VIEWS = frozenset({'reshape', 'transpose', 'broadcast_to'})
INTEGER = frozenset('cast add sub mul shift_left shift_right bit_and bit_or bit_xor '
                    'lt le gt ge eq ne logical_not logical_and logical_or logical_xor'.split())


def _literal_effects(node):
    if node.op in {'constant', 'constant_table'}:
        return ()
    if node.op in VIEWS:
        return _literal_effects(node.args[0])
    if node.op == 'after':
        nested = _literal_effects(node.args[1])
        return None if nested is None else (node.args[0], *nested)
    return None


def simplify(kernel, bindings=None):
    public = bindings is None
    bindings = {} if bindings is None else bindings
    mapping, spans, pure, effects, loops = {}, {}, {}, {}, {}
    for node in kernel.nodes:
        args = tuple(mapping[a] for a in node.args)
        current = node if all(a is b for a, b in zip(args, node.args)) else replace(node, args=args)
        if node.op == 'loop_result':
            key = loop_key(current)
            if key not in loops:
                body = loop_region(current)
                count = node.attr('state_count')
                trips = spans[node.args[0]]
                env = {f'capture_{i}': spans[n] for i, n in enumerate(node.args[count + 1:])}
                if trips is not None and 0 < trips.high < 2**31:
                    env['iteration'] = Bounds(0, trips.high - 1)
                # State evolves; initial-state bounds cannot constrain later iterations.
                transformed = simplify(body, env)
                loops[key] = None if transformed is body else transformed
            transformed = loops[key]
            if transformed is not None:
                attrs = dict(current.attrs)
                attrs['body'] = _canonical_region(transformed, current.attr('body'))
                current = replace(current, attrs=tuple(attrs.items()),
                                  source=current.source.with_regions((('body', transformed),)))
        if node.op in {'input', 'buffer_input'}:
            span = bindings.get(node.attr('name'), domain(node.dtype))
        elif node.op == 'axis_extent':
            size = node.args[0].shape[node.attr('axis')]
            span = Bounds(size, size) if type(size) is int else None
        elif node.op == 'after':
            span = spans[node.args[1]]
        else:
            span = evaluate(node, [spans[a] for a in node.args])
        safe = node.op in VIEWS | {'constant', 'constant_table', 'input', 'arange', 'select'}
        if node.op in INTEGER:
            safe = domain(node.dtype) is not None and all(domain(a.dtype) is not None for a in node.args)
        safe = safe and all(pure[a] for a in node.args)
        if node.op == 'axis_extent':
            safe = node.args[0].op == 'buffer_input'
        if node.op in {'floor_div', 'modulo'}:
            numerator, divisor = (spans[a] for a in node.args)
            safe = (all(pure[a] for a in node.args) and divisor is not None
                    and not divisor.low <= 0 <= divisor.high and numerator is not None
                    and not (divisor.low <= -1 <= divisor.high and numerator.low == domain(node.dtype).low))
        dependencies = tuple(dict.fromkeys(e for a in node.args for e in effects[a])) if safe else ()
        if node.op == 'after':
            safe = pure[node.args[1]]
            dependencies = (mapping[node.args[0]], *effects[node.args[1]]) if safe else ()
        if node.op == 'select':
            condition = spans[node.args[0]]
            if pure[node.args[0]] and condition is not None and condition.low == condition.high:
                chosen, ignored = (1, 2) if condition.low else (2, 1)
                discarded = _literal_effects(args[ignored])
                retained = effects[node.args[0]]
                # Keep independent eager effects in place, including failure order.
                reachable = set(Kernel('retained_select', (*retained, args[chosen])).nodes) if discarded else set()
                if discarded is not None and all(e in reachable for e in discarded):
                    current = args[chosen]
                    if current.shape != node.shape:
                        current = current.broadcast_to(node.shape)
                    for dependency in reversed(retained):
                        current = after(dependency, current)
                    span, safe = spans[node.args[chosen]], pure[node.args[chosen]]
                    dependencies = (*retained, *effects[node.args[chosen]]) if safe else ()
        mapping[node], spans[node], pure[node], effects[node] = current, span, safe, dependencies
    if all(mapping[n] is n for n in kernel.nodes):
        return kernel
    result = Kernel(kernel.name, tuple(mapping[n] for n in kernel.outputs), locations=kernel.locations)
    if public and (len(result.inputs) != len(kernel.inputs)
                   or any(a is not b for a, b in zip(result.inputs, kernel.inputs))):
        return kernel
    return result
