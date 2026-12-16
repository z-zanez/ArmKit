"""Guard costly pure select branches without leaking partial-lane values."""
from .lowering import Instruction


_ARITHMETIC = frozenset({
    'add', 'sub', 'mul', 'div', 'sqrt', 'abs', 'fma', 'exp', 'log', 'tanh',
    'pow', 'cast', 'minimum', 'maximum', 'lt', 'le', 'gt', 'ge', 'eq', 'ne',
    'logical_and', 'logical_or', 'logical_xor', 'logical_not', 'select',
})
_LEAVES = frozenset({'input', 'constant', 'arange', 'index', 'gather',
                     'reshape', 'transpose', 'broadcast_to', 'sum', 'min', 'max'})

def expensive(node):
    # Inlined elementary functions can be cheaper than a vector-level branch.
    # General power uses a substantially longer helper; trivial powers do not.
    return (node.op == 'pow' and not
            (node.args[1].op == 'constant' and node.args[1].attr('value') in {0, 1, 2}))


def costly(owned, shape):
    if any(expensive(value) for value in owned):
        return True
    weights = {'div': 16, 'sqrt': 8, 'fma': 2, 'exp': 16, 'log': 16,
               'tanh': 16, 'cast': 0}
    return sum(weights.get(value.op, 1) for value in owned
               if value.shape == shape and value.dtype.value == 'f32') >= 32


def branch_plans(kernel):
    users, pure = {}, {}
    for node in kernel.nodes:
        for arg in node.args:
            users.setdefault(arg, set()).add(node)
        pure[node] = (node.op in _ARITHMETIC | _LEAVES
                      and all(pure.get(arg, False) for arg in node.args))
    outputs = frozenset(kernel.outputs)
    plans = {}
    for node in kernel.nodes:
        if node.op != 'select' or node.dtype.value != 'f32':
            continue
        branches = []
        for root in node.args[1:]:
            owned, pending = set(), [root]
            if root.shape != node.shape or not pure.get(root) or node.args[1] is node.args[2]:
                branches.append(None)
                continue
            while pending and len(owned) <= 64:
                value = pending.pop()
                if (value in owned or value in outputs or value.op not in _ARITHMETIC
                        or value.shape not in {(), node.shape}
                        or not users.get(value, set()) <= owned | {node}):
                    continue
                owned.add(value)
                pending.extend(value.args)
            if root not in owned or len(owned) > 64 or not costly(owned, node.shape):
                branches.append(None)
                continue
            frontier = {arg for value in owned for arg in value.args if arg not in owned}
            shared = {v for v in frontier if v in outputs or not users.get(v, set()) <= owned}
            branches.append((frozenset(owned), tuple(v for v in kernel.nodes if v in shared)))
        if any(branches):
            plans[node] = tuple(branches)
    return plans


def register_region(driver, nodes, outputs):
    """Analyze the actual lowered region, whose nodes have private identities."""
    from types import SimpleNamespace
    from .select_group import plans as group_plans
    from .select_chains import plans as chain_plans

    region = SimpleNamespace(nodes=nodes, outputs=outputs)
    for attribute, analyze in (('_select_math_plans', branch_plans),
                               ('_select_group_plans', group_plans),
                               ('_select_chain_plans', chain_plans)):
        table = getattr(driver, attribute, None)
        if table is None:
            table = analyze(driver.kernel)
            setattr(driver, attribute, table)
        for node in nodes:
            table.pop(node, None)
        table.update(analyze(region))


def cloned_value(driver, source, original):
    """Preserve a select's proven mask when its cache fill clones the root."""
    if (source.op != 'select' or original.op != 'select'
            or source.type != original.type or source.args != original.args
            or source.attrs != original.attrs):
        return
    table = getattr(driver, '_select_math_plans', {})
    if original in table:
        table[source] = table[original]
    chains = getattr(driver, '_select_chain_plans', {})
    if original in chains:
        chains[source] = chains[original]


def lower(driver, node, indices, axis, predicate, body, cache):
    from .select_chains import MARKER, lower as chain_select
    if MARKER in cache:
        return None
    combined = chain_select(driver, node, indices, axis, predicate, body, cache)
    if combined is not None:
        return combined
    from .select_group import lower as grouped_select
    grouped = grouped_select(driver, node, indices, axis, predicate, body, cache)
    if grouped is not None:
        return grouped
    if node in driver.materialized or node in driver.filling_materialized:
        return None
    plans = getattr(driver, '_select_math_plans', None)
    if plans is None:
        plans = driver._select_math_plans = branch_plans(driver.kernel)
    branches = plans.get(node)
    if branches is None:
        return None
    if any(value in driver.materialized or value in driver.region_values
           or value in driver.filling_materialized
           for plan in branches if plan for value in plan[0]):
        return None

    def expression(value, pg, block, values):
        shift = len(node.shape) - len(value.shape)
        direction = axis - shift if axis >= shift else -1
        return driver.vector_expression(value, indices[shift:], direction, pg, block, values)

    condition = expression(node.args[0], predicate, body, cache)
    # Shared dependencies are evaluated under the original predicate. Values
    # created under a narrower predicate never enter the caller's cache.
    for plan in branches:
        if plan:
            for value in plan[1]:
                expression(value, predicate, body, cache)
    values = []
    for position, (root, plan) in enumerate(zip(node.args[1:], branches)):
        if plan is None:
            values.append(expression(root, predicate, body, cache))
            continue
        active = driver.emit(body, 'arm_logical_and' if position == 0 else 'arm_logical_not',
                             'vpred', predicate, *([predicate, condition] if position == 0 else [condition]))
        needed = driver.emit(body, 'arm_any', 'bool', active)
        taken, skipped = [], []
        computed = expression(root, active, taken, dict(cache))
        zero = driver.emit(skipped, 'arm_splat', 'vf32', driver.const(skipped, 0, 'f32'))
        result = driver.value('vf32')
        body.append(Instruction('if_values', args=(needed, computed, zero),
            attrs={'results': (result,), 'then_count': len(taken)}, body=taken + skipped))
        values.append(result)
    return driver.emit(body, 'arm_select', 'vf32', predicate, condition, *values)
