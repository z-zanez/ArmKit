"""Specialize pure column bodies when a reused state mask is uniformly false."""
from dataclasses import replace
import math

from .control_flow import cond
from .ir import Kernel, as_tensor
from .partition import POINTWISE


def uniform_bool(node):
    if node.dtype.value != 'bool':
        return None
    while node.op in {'broadcast_to', 'reshape'}:
        node = node.args[0]
    if node.op == 'constant' and type(node.attr('value')) is bool:
        return node.attr('value')
    return None


def inactive_body(region, predicate):
    mapping = {}
    for node in region.nodes:
        if node == predicate:
            value = as_tensor(False, 'bool').broadcast_to(node.shape)
        else:
            value = replace(node, args=tuple(mapping[a] for a in node.args))
            if value.op == 'select':
                flag = uniform_bool(value.args[0])
                if flag is not None:
                    value = value.args[1 if flag else 2].broadcast_to(value.shape)
            elif value.op in {'logical_and', 'logical_or'}:
                left, right = (uniform_bool(a) for a in value.args)
                terminal = value.op == 'logical_or'
                if left is terminal or right is terminal:
                    value = as_tensor(terminal, 'bool').broadcast_to(value.shape)
                elif left is not None:
                    value = value.args[1].broadcast_to(value.shape)
                elif right is not None:
                    value = value.args[0].broadcast_to(value.shape)
            elif value.op == 'logical_not':
                flag = uniform_bool(value.args[0])
                if flag is not None:
                    value = as_tensor(not flag, 'bool').broadcast_to(value.shape)
        mapping[node] = value
    return Kernel(region.name, tuple(mapping[n] for n in region.outputs))


def necessary_gate(predicate, dependencies):
    """Find a cheap conjunct whose false lanes prove the full mask false."""
    if not any(n.op in {'sum', 'min', 'max'} for n in dependencies):
        return None
    allowed = {'input', 'constant', 'arange', 'reshape', 'broadcast_to', 'cast',
               'add', 'sub', 'mul', 'abs', 'minimum', 'maximum',
               'lt', 'le', 'gt', 'ge', 'eq', 'ne', 'logical_not',
               'logical_and', 'logical_or', 'logical_xor'}
    terms, pending = [], [predicate]
    while pending:
        node = pending.pop()
        if node.op == 'logical_and':
            pending.extend(node.args)
        else:
            terms.append(node)
    candidates = []
    for term in terms:
        if term == predicate or term.shape != predicate.shape:
            continue
        nodes = Kernel('necessary_gate', term).nodes
        if (any(n.op not in allowed or len(n.shape) > 1 for n in nodes)
                or not any(n.op == 'input' and n.attr('name').startswith(
                    ('state_', 'local_state_')) for n in nodes)):
            continue
        cost = sum(math.prod(n.shape) for n in nodes if n.op not in
                   {'input', 'constant', 'arange', 'reshape', 'broadcast_to'})
        candidates.append((cost, term))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def implied_gate(gate, condition):
    """A true maximum comparison implies at least one matching true lane."""
    if condition is None:
        return False
    from .loop_invariants import _PURE
    matched = {}
    def same(left, right):
        if left is right:
            return True
        pair = left, right
        if pair not in matched:
            matched[pair] = False
            if left.op == right.op and left.type == right.type and left.attrs == right.attrs:
                if left.op == 'input':
                    matched[pair] = left.attr('name').startswith(('state_', 'local_state_', 'capture_'))
                elif left.op in _PURE and len(left.args) == len(right.args):
                    matched[pair] = all(same(a, b) for a, b in zip(left.args, right.args))
        return matched[pair]
    pending = [condition.outputs[0]]
    while pending:
        test = pending.pop()
        if test.op == 'logical_and':
            pending.extend(test.args)
            continue
        if test.op != 'gt' or test.args[0].op != 'max':
            continue
        reduction, threshold = test.args
        source = reduction.args[0]
        if len(source.shape) != 1 or reduction.shape:
            continue
        if gate.op == 'gt' and same(gate.args[0], source) and same(gate.args[1], threshold):
            return True
        if (source.op == 'cast' and same(source.args[0], gate)
                and threshold.op == 'constant' and threshold.attr('value') == 0):
            return True
    return False


def specialize(region, *, condition=None):
    from .loop_body_tiles import _bind
    expensive = {'pow', 'exp', 'log', 'tanh', 'sqrt', 'div'}
    allowed = (POINTWISE - {'after'}) | {'input', 'constant', 'arange', 'reshape',
        'transpose', 'index', 'gather', 'sum', 'min', 'max'}
    if any(n.op not in allowed or any(type(d) is not int for d in n.shape) for n in region.nodes):
        return region
    dependent = {}
    users = {n: [] for n in region.nodes}
    for node in region.nodes:
        dependent[node] = (node.op == 'input' and
            node.attr('name').startswith(('state_', 'local_state_'))) or any(dependent[a] for a in node.args)
        for arg in node.args:
            users[arg].append(node)
    original_cost = sum(n.op in expensive for n in region.nodes)
    best = None
    for predicate in region.nodes:
        if (predicate.dtype.value != 'bool' or len(predicate.shape) != 1
                or not predicate.shape[0] or not dependent[predicate]):
            continue
        dependencies = frozenset(Kernel('predicate', (predicate,)).nodes)
        if any(n.op in {'pow', 'exp', 'log', 'tanh', 'sin', 'cos'} for n in dependencies):
            continue
        alternative = inactive_body(region, predicate)
        savings = original_cost - sum(n.op in expensive for n in alternative.nodes)
        if savings < 2 or len(alternative.nodes) * 2 > len(region.nodes):
            continue
        score = savings, len(users[predicate]), -len(dependencies)
        if best is None or score > best[0]:
            best = score, predicate, alternative, dependencies
    if best is None:
        return region
    _, predicate, alternative, dependencies = best
    shared = (predicate, *(n for n in region.nodes if n != predicate and n in dependencies
              and n.op in {'sum', 'min', 'max', 'sqrt', 'div'}
              and any(user not in dependencies for user in users[n])))
    names = tuple(p.attr('name') for p in region.inputs)
    def hot(*values):
        return _bind(region, dict(zip(names, values)), zip(shared, values[len(names):]))
    def cold(*values):
        return _bind(alternative, dict(zip(names, values)))
    result = cond(predicate.cast('i32').max() > 0, hot, cold, captures=(*region.inputs, *shared))
    gate = necessary_gate(predicate, dependencies)
    if gate is not None and not implied_gate(gate, condition):
        inner = Kernel(region.name, result)
        def warm(*values):
            return _bind(inner, dict(zip(names, values)))
        # Capture only original inputs here; the full mask stays in the warm branch.
        result = cond(gate.cast('i32').max() > 0, warm, cold, captures=region.inputs)
    return Kernel(region.name, result)
