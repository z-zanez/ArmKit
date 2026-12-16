"""Share ordered division chains across disjoint pointwise select arms."""
from collections import defaultdict

from .lowering import Instruction

MARKER = ('select-chain-active',)
_CHEAP = {'input', 'constant', 'arange', 'add', 'sub', 'mul', 'abs', 'fma',
          'minimum', 'maximum', 'select', 'lt', 'le', 'gt', 'ge', 'eq', 'ne',
          'logical_and', 'logical_or', 'logical_xor', 'logical_not', 'cast',
          'index', 'gather', 'reshape', 'transpose', 'broadcast_to'}
_PURE = _CHEAP | {'div', 'sqrt', 'pow', 'exp', 'log', 'tanh', 'sum', 'min', 'max'}
_POINTWISE = (_CHEAP - {'index', 'gather', 'reshape', 'transpose', 'broadcast_to'}) | {
    'div', 'sqrt', 'pow', 'exp', 'log', 'tanh'}


def dependencies(root):
    seen, pending = set(), [root]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(node.args)
    return seen


def required(root, target):
    """Whether evaluating root necessarily demands target on the same lane."""
    memo = {}

    def visit(node):
        if node is target:
            return True
        if node not in memo:
            if node.op == 'select':
                condition, left, right = node.args
                memo[node] = visit(condition) or (visit(left) and visit(right))
            else:
                memo[node] = any(visit(arg) for arg in node.args)
        return memo[node]

    return visit(root)


def same_coordinates(root, target):
    """Every use of the shared value must preserve its lane coordinates."""
    memo = {}

    def visit(node):
        if node is target:
            return True, True
        if node not in memo:
            uses = [visit(arg) for arg in node.args]
            contains = any(found for found, _ in uses)
            valid = not contains or (node.op in _POINTWISE
                                      and all(valid for _, valid in uses))
            memo[node] = contains, valid
        return memo[node]

    return visit(root)[1]


def plans(kernel):
    users, pure = defaultdict(set), {}
    for node in kernel.nodes:
        for arg in node.args:
            users[arg].add(node)
        pure[node] = node.op in _PURE and all(pure.get(a, False) for a in node.args)
    outputs = set(kernel.outputs)
    result = {}
    for node in kernel.nodes:
        if node.op != 'select' or node.dtype.value != 'f32' or not pure[node] or not node.shape:
            continue
        conditions, arms, selections, value = [], [], [], node
        while value.op == 'select' and value.type == node.type and len(arms) < 3:
            selections.append(value)
            conditions.append(value.args[0])
            arms.append(value.args[1])
            value = value.args[2]
        arms.append(value)
        if any(arm.shape not in {(), node.shape} for arm in arms):
            continue
        condition_nodes = set().union(*(dependencies(c) for c in conditions))
        groups = defaultdict(dict)
        for index, arm in enumerate(arms):
            nodes = dependencies(arm)
            for root in kernel.nodes:
                if root not in nodes or root.op != 'div' or root.type != node.type:
                    continue
                chain, divisors, current = [], [], root
                while current.op == 'div' and current.type == node.type and len(chain) < 5:
                    chain.append(current)
                    divisors.append(current.args[1])
                    current = current.args[0]
                if (not 2 <= len(chain) <= 4 or current.dtype.value != 'f32'
                        or current.shape not in {(), node.shape}
                        or any(d.dtype.value != 'f32' or d.shape not in {(), node.shape} for d in divisors)
                        or set(chain) & (condition_nodes | outputs)
                        or any(not users[n] <= nodes | ({s for s in selections if n in s.args[1:]}
                                                       if n is arm else set()) for n in chain)
                        or not required(arm, root) or not same_coordinates(arm, root)):
                    continue
                key = tuple(reversed(divisors))
                if index in groups[key]:
                    groups[key][index] = None
                else:
                    groups[key][index] = (root, current, tuple(chain))
        choices = [(key, members) for key, members in groups.items()
                   if len(members) >= 2 and all(members.values())
                   and len({m[0] for m in members.values()}) == len(members)]
        if choices:
            divisors, members = max(choices, key=lambda pair: len(pair[0]) * (len(pair[1])-1))
            # Share one pair; additional arms keep their original masked path.
            members = dict(tuple(members.items())[:2])
            shared = set.intersection(*(dependencies(arm) for arm in arms))
            shared = {value for value in shared if value.op in _CHEAP and required(node, value)}
            interior = {arg for value in shared for arg in value.args}
            frontier = tuple(value for value in kernel.nodes if value in shared-interior)
            result[node] = (tuple(conditions), tuple(arms), divisors, members, frontier)
    return result


def resident_preparation(driver, node, indices, axis, plan, cache):
    """Do not trade divisions for new dynamic vector addressing paths."""
    _, arms, divisors, members, frontier = plan
    ready = {root for root, _, _ in members.values()} | set(frontier)
    pending = [*arms, *divisors, *(m[1] for m in members.values())]
    seen = set()
    while pending:
        value = pending.pop()
        if value in seen or value in ready or not value.shape:
            continue
        seen.add(value)
        if (value in driver.region_values or value in driver.materialized
                or value in driver.row_cache_values):
            continue
        if len(value.shape) > len(node.shape):
            return False
        shift = len(node.shape)-len(value.shape)
        positions = indices[shift:]
        direction = axis-shift if axis >= shift else -1
        group = driver.group_key(value, positions, direction)
        key = (value, tuple(0 if dim == 1 else index.name
                            for dim, index in zip(value.shape, positions)), direction)
        if group in cache or key in cache:
            continue
        if value.op == 'input':
            return False
        if value.op == 'gather':
            origin = value.args[0]
            while origin.op in {'reshape', 'transpose'} and origin not in driver.materialized:
                origin = origin.args[0]
            if origin not in driver.materialized and origin.op != 'constant_table':
                return False
            pending.extend(value.args[1:])
        else:
            pending.extend(value.args)
    return True


def lower(driver, node, indices, axis, predicate, body, cache):
    if MARKER in cache or node in driver.materialized or node in driver.filling_materialized:
        return None
    table = getattr(driver, '_select_chain_plans', None)
    if table is None:
        table = driver._select_chain_plans = plans(driver.kernel)
    plan = table.get(node)
    if plan is None:
        return None
    if not resident_preparation(driver, node, indices, axis, plan, cache):
        return None
    conditions, arms, divisors, members, frontier = plan
    chains = {n for _, _, chain in members.values() for n in chain}
    stored = set(driver.materialized) | set(driver.region_values) | set(driver.filling_materialized)
    if chains & stored or chains & set(driver.row_cache_values):
        return None
    roots = {root for root, _, _ in members.values()}
    seen, pending = set(), [*conditions, *arms, *divisors, *(m[1] for m in members.values())]
    while pending:
        value = pending.pop()
        if value in seen or value in roots or value in stored:
            continue
        if value.op not in _CHEAP or len(seen) >= 96:
            return None
        seen.add(value)
        pending.extend(value.args)

    def coordinates(value):
        shift = len(node.shape) - len(value.shape)
        return indices[shift:], axis-shift if axis >= shift else -1

    def expression(value, pg, block, values):
        positions, direction = coordinates(value)
        return driver.vector_expression(value, positions, direction, pg, block, values)

    # Values required on every arm retain one full-predicate evaluation.
    cache = dict(cache)
    for value in frontier:
        expression(value, predicate, body, cache)
    remaining, masks = predicate, []
    for condition in conditions:
        selected = expression(condition, predicate, body, cache)
        masks.append(driver.emit(body, 'arm_logical_and', 'vpred', remaining, remaining, selected))
        remaining = driver.emit(body, 'arm_logical_not', 'vpred', remaining, selected)
    masks.append(remaining)
    covered = len(members) == len(arms)
    active = predicate if covered else masks[next(iter(members))]
    if not covered:
        for index in tuple(members)[1:]:
            active = driver.emit(body, 'arm_logical_or', 'vpred', predicate, active, masks[index])
    def private_cache():
        return {**cache, MARKER: True}

    def mixed(block):
        merged = None
        for index, (_, numerator, _) in members.items():
            computed = expression(numerator, masks[index], block, private_cache())
            merged = (computed if merged is None else
                      driver.emit(block, 'arm_select', 'vf32', active, masks[index], computed, merged))
        common = private_cache()
        for divisor in divisors:
            denominator = expression(divisor, active, block, common)
            merged = driver.emit(block, 'arm_div', 'vf32', active, merged, denominator)
        combined = None
        for index, (root, _, _) in members.items():
            values = dict(common)
            positions, direction = coordinates(root)
            values[driver.group_key(root, positions, direction)] = merged
            computed = expression(arms[index], masks[index], block, values)
            combined = (computed if combined is None else
                        combined if computed is combined else
                        driver.emit(block, 'arm_select', 'vf32', active, masks[index], computed, combined))
        return combined

    def choose(block, condition, yes, no):
        taken, skipped = [], []
        left, right = yes(taken), no(skipped)
        value = driver.value('vf32')
        block.append(Instruction('if_values', args=(condition, left, right),
                     attrs={'results': (value,), 'then_count': len(taken)}, body=taken+skipped))
        return value

    def single(index, block):
        return expression(arms[index], masks[index], block, private_cache())

    def zero(block):
        return driver.emit(block, 'arm_splat', 'vf32', driver.const(block, 0, 'f32'))

    first, second = members
    any_first = driver.emit(body, 'arm_any', 'bool', masks[first])
    any_second = driver.emit(body, 'arm_any', 'bool', masks[second])
    result = choose(body, any_first,
        lambda block: choose(block, any_second, mixed, lambda b: single(first, b)),
        lambda block: single(second, block) if covered else
            choose(block, any_second, lambda b: single(second, b), zero))
    for index, arm in enumerate(arms):
        if index not in members:
            value = expression(arm, masks[index], body, dict(cache))
            result = driver.emit(body, 'arm_select', 'vf32', predicate, masks[index], value, result)
    return result
