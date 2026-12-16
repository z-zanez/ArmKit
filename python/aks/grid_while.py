"""Widened integer loop invariants and conservative Boolean guard refinement."""

from dataclasses import replace
from .grid_intervals import Bounds, bounds, domain, singleton
from .ir import Kernel
from .reference_views import VIEW_OPS


def _join(left, right):
    # Unchanged captures retain relational domains across alternative guards.
    if left is right: return left
    a, b = bounds(left), bounds(right)
    if a is not None and b is not None:
        return Bounds(min(a.low, b.low), max(a.high, b.high))
    return left if left is right else None


def _union(left, right):
    if left is None: return right
    if right is None: return left
    return {name: _join(left[name], right[name]) for name in left}


def refine_condition(condition, bindings, analyze):
    """Enclose states for which a scalar condition is true, without sampling data."""
    def raw(node, env):
        if node.op in ('input', 'buffer_input'): return env.get(node.attr('name'))
        if node.op in VIEW_OPS:
            root = raw(node.args[0], env)
            return replace(root, shape=node.shape, views=root.views + (node,))
        return analyze(Kernel('grid_guard', node), env)[0]

    def read(node, env):
        return bounds(raw(node, env), node.dtype)

    def restrict(node, interval, env):
        if interval.low > interval.high: return None
        if node.op == 'after': return restrict(node.args[1], interval, env)
        if node.op == 'input' and not node.shape:
            value = read(node, env)
            if value is not None:
                interval = Bounds(max(value.low, interval.low), min(value.high, interval.high))
                if interval.low > interval.high: return None
                if (interval.low, interval.high) == (value.low, value.high): return env
                env = dict(env)
                env[node.attr('name')] = interval
        return env

    def assume(node, truth, env):
        if env is None: return None
        value = read(node, env)
        if singleton(value) is not None and bool(singleton(value)) != truth: return None
        op = node.op
        if op == 'input' and node.dtype.value == 'bool':
            return restrict(node, Bounds(int(truth), int(truth)), env)
        if op == 'after': return assume(node.args[1], truth, env)
        if op == 'logical_not': return assume(node.args[0], not truth, env)
        if op in ('logical_and', 'logical_or'):
            a, b = node.args
            if (op == 'logical_and') == truth:
                return assume(b, truth, assume(a, truth, env))
            return _union(assume(a, truth, env), assume(b, truth, env))
        if op == 'conditional_result':
            from .control_flow import regions
            result = None
            for selected, (_, branch) in zip((True, False), regions(node)):
                narrowed = assume(node.args[0], selected, env)
                if narrowed is None: continue
                captures = {f'capture_{i}': raw(arg, narrowed) for i, arg in enumerate(node.args[1:])}
                branch_env = assume(branch.outputs[node.attr('output_index')], truth, captures)
                if branch_env is None: continue
                for i, arg in enumerate(node.args[1:]):
                    interval = bounds(branch_env[f'capture_{i}'])
                    if interval is not None:
                        narrowed = restrict(arg, interval, narrowed)
                        if narrowed is None: break
                result = _union(result, narrowed)
            return result
        if op not in ('lt', 'le', 'gt', 'ge', 'eq', 'ne'): return env
        a, b = node.args
        if a.dtype.value not in ('i8', 'u8', 'i32') or a.shape or b.shape: return env
        left, right = read(a, env), read(b, env)
        if not truth: op = {'lt':'ge', 'le':'gt', 'gt':'le', 'ge':'lt', 'eq':'ne', 'ne':'eq'}[op]
        if op in ('gt', 'ge'):
            a, b, left, right = b, a, right, left
            op = 'lt' if op == 'gt' else 'le'
        if op in ('lt', 'le'):
            delta = int(op == 'lt')
            first = Bounds(left.low, min(left.high, right.high-delta))
            second = Bounds(max(right.low, left.low+delta), right.high)
        elif op == 'eq':
            first = second = Bounds(max(left.low, right.low), min(left.high, right.high))
        else:
            return env
        env = restrict(a, first, env)
        return restrict(b, second, env) if env is not None else None

    return assume(condition.outputs[0], True, dict(bindings))


def while_invariant(condition, body, initial, captured, dtypes, analyze):
    """Prove a post-fixed point; finite widening falls back to the dtype domain."""
    initial = tuple(bounds(value, dtype) for value, dtype in zip(initial, dtypes))
    header = initial

    def environment(states):
        return dict(captured, **{f'state_{i}': value for i, value in enumerate(states)})

    def step(states):
        entered = refine_condition(condition, environment(states), analyze)
        if entered is None: return initial, None
        result = analyze(body, entered)
        candidate = tuple(_join(start, bounds(value, dtype))
                          for start, value, dtype in zip(initial, result, dtypes))
        return candidate, entered

    for iteration in range(8):
        candidate, entered = step(header)
        if all(old is None or (new is not None and old.low <= new.low and new.high <= old.high)
               for old, new in zip(header, candidate)):
            return environment(header), entered, header
        updated = []
        for old, new, dtype in zip(header, candidate, dtypes):
            combined = _join(old, new)
            if iteration and old is not None and combined is not None:
                limits = domain(dtype)
                combined = Bounds(limits.low if combined.low < old.low else old.low,
                                  limits.high if combined.high > old.high else old.high)
            updated.append(combined)
        header = tuple(updated)
    # The full dtype domain is an invariant even for wrapping or coupled state.
    header = tuple(domain(dtype) for dtype in dtypes)
    _, entered = step(header)
    return environment(header), entered, header
