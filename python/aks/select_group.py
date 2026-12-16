"""Coordinate-local predication for related pure select outputs."""
from .lowering import Instruction
from .select_math import _ARITHMETIC, _LEAVES, expensive


def plans(kernel):
    users, pure, groups = {}, {}, {}
    for node in kernel.nodes:
        for arg in node.args:
            users.setdefault(arg, set()).add(node)
        pure[node] = node.op in _ARITHMETIC | _LEAVES and all(pure.get(a, False) for a in node.args)
        if node.op == 'select' and node.dtype.value == 'f32' and pure[node]:
            groups.setdefault((node.args[0], node.shape), []).append(node)
    outputs = set(kernel.outputs)
    result = {}
    for (condition, shape), members in groups.items():
        if not 2 <= len(members) <= 8:
            continue
        member_set = set(members)
        condition_values, pending = set(), [condition]
        while pending:
            node = pending.pop()
            if node not in condition_values:
                condition_values.add(node)
                pending.extend(node.args)
        for side in (1, 2):
            roots = tuple(n.args[side] for n in members)
            if any(r.shape not in {(), shape} for r in roots):
                continue
            owned, pending = set(), set(roots)
            for node in reversed(kernel.nodes):
                if (node not in pending or node in outputs or node in condition_values
                        or node in member_set or node.op not in _ARITHMETIC
                        or node.shape not in {(), shape}
                        or not users.get(node, set()) <= owned | member_set):
                    continue
                owned.add(node)
                pending.update(node.args)
            if not owned or len(owned) > 128:
                continue
            weights = {'div': 4, 'sqrt': 4, 'exp': 16, 'log': 16, 'tanh': 16, 'cast': 0}
            cost = sum(weights.get(n.op, 1) for n in owned if n.shape == shape)
            if not any(expensive(n) for n in owned) and cost < 96:
                continue
            frontier = {a for n in owned for a in n.args if a not in owned} | (set(roots) - owned)
            if frontier & member_set:
                continue
            frontier = {n for n in frontier if n in outputs
                        or not users.get(n, set()) <= owned | member_set}
            plan = (tuple(members), roots, frozenset(owned), tuple(n for n in kernel.nodes if n in frontier), side)
            for member in members:
                result.setdefault(member, {})[side] = plan
    return result


def lower(driver, node, indices, axis, predicate, body, cache):
    marker = ('select-group-active',)
    if marker in cache:
        return None
    if node in driver.materialized or node in driver.region_values or node in driver.filling_materialized:
        return None
    table = getattr(driver, '_select_group_plans', None)
    if table is None:
        table = driver._select_group_plans = plans(driver.kernel)
    choices = table.get(node)
    if not choices:
        return None

    caller_cache = cache
    cache = dict(cache)
    cache[marker] = True
    choices = {side: plan for side, plan in choices.items() if not any(
        n in driver.materialized or n in driver.region_values or n in driver.filling_materialized
        for n in plan[2])}
    if not choices:
        return None

    def expression(value, pg, block, values):
        shift = len(node.shape) - len(value.shape)
        direction = axis - shift if axis >= shift else -1
        return driver.vector_expression(value, indices[shift:], direction, pg, block, values)

    condition = expression(node.args[0], predicate, body, cache)
    values = []
    for side in (1, 2):
        plan = choices.get(side)
        if plan is None:
            values.append(expression(node.args[side], predicate, body, cache))
            continue
        key = ('select-group', plan, tuple(i.name for i in indices), axis, predicate.name)
        if key not in cache:
            members, roots, owned, frontier, _ = plan
            full = dict(cache)
            full[marker] = True
            for value in frontier:
                expression(value, predicate, body, full)
            full.pop(marker)
            cache.update(full)
            active = driver.emit(body, 'arm_logical_and' if side == 1 else 'arm_logical_not',
                'vpred', predicate, *([predicate, condition] if side == 1 else [condition]))
            needed = driver.emit(body, 'arm_any', 'bool', active)
            taken, skipped = [], []
            narrowed = dict(full)
            narrowed[marker] = True
            computed = tuple(expression(root, active, taken, narrowed) for root in roots)
            zero = driver.emit(skipped, 'arm_splat', 'vf32', driver.const(skipped, 0, 'f32'))
            results = tuple(driver.value('vf32') for _ in roots)
            body.append(Instruction('if_values', args=(needed, *computed, *(zero for _ in roots)),
                attrs={'results': results, 'then_count': len(taken)}, body=taken + skipped))
            cache[key] = results
        values.append(cache[key][plan[0].index(node)])
    result = driver.emit(body, 'arm_select', 'vf32', predicate, condition, *values)
    cache.pop(marker)
    caller_cache.update(cache)
    return result
