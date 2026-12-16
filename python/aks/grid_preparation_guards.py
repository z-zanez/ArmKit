"""Uniform branch predicates for already-proven owner-local preparations."""
from dataclasses import replace

from .control_flow import conditional_key, loop_key, regions
from .ir import Kernel


def scope_guards(kernel):
    """Collect conservative path clauses; unknown conditions add no restriction."""
    result = {}
    root_inputs = {node.attr('name'): node for node in kernel.inputs}

    def collect(graph, incoming, clause):
        memo = dict(incoming)

        def normalize(node):
            if node not in memo:
                memo[node] = replace(node, args=tuple(normalize(a) for a in node.args)) if node.args else node
            return memo[node]

        seen = set()
        for node in graph.nodes:
            if node.op == 'loop_result':
                key = ('loop', loop_key(node))
                if key not in seen:
                    seen.add(key)
                    result.setdefault(node.attr('body'), []).append(clause)
            elif node.op == 'conditional_result':
                key = ('conditional', conditional_key(node))
                if key in seen:
                    continue
                seen.add(key)
                condition, positive = normalize(node.args[0]), True
                # Read only the immutable scalar input early. Original effects
                # and their order remain in the numerical computation.
                while condition.op in {'logical_not', 'after'}:
                    if condition.op == 'logical_not':
                        positive, condition = not positive, condition.args[0]
                    else:
                        condition = condition.args[1]
                name = condition.attr('name') if condition.op == 'input' else None
                recognized = (name in root_inputs and condition == root_inputs[name]
                              and not condition.shape and condition.dtype.value == 'bool')
                actual = tuple(normalize(a) for a in node.args[1:])
                for index, (_, branch) in enumerate(regions(node)):
                    bindings = {p: actual[int(p.attr('name').split('_')[-1])] for p in branch.inputs}
                    terms = clause + ((name, positive if index == 0 else not positive),) if recognized else clause
                    collect(branch, bindings, terms)

    collect(kernel, {}, ())
    return result


def simplify(clauses):
    """None denotes unconditional execution; an empty tuple denotes never."""
    if not clauses or () in clauses:
        return None
    normalized = []
    for clause in clauses:
        values = {}
        for name, value in clause:
            values.setdefault(name, set()).add(value)
        if any(len(value) > 1 for value in values.values()):
            continue
        normalized.append(tuple(sorted((name, next(iter(value))) for name, value in values.items())))
    normalized = tuple(dict.fromkeys(normalized))
    if any(len(c) == 1 and ((c[0][0], not c[0][1]),) in normalized for c in normalized):
        return None
    return normalized


def _value_key(read):
    return (Kernel('shared_value', read.value).digest, read.axes, read.iteration, read.trips, read.grid)


def index_preparation_scopes(reads):
    """Index all uses of a packed value, preserving their original order."""
    scopes = {}
    for read in reads:
        scopes.setdefault(_value_key(read), []).append(read.scope)
    return scopes


def attach(plan, kernel, schedule, target, grid):
    """Annotate a selected plan, after all bounds/effect/alias eligibility checks."""
    if (plan is None or not plan.domain_axes
            or not any(node.op == 'conditional_result' for node in kernel.nodes)):
        return plan
    from .arm_pipeline import plan_arm_request
    from .grid_shared_domain import ordered_reads
    from .grid_shared_packing import plan as read_plan
    _, block, _ = plan_arm_request(kernel, schedule, target)
    scopes = scope_guards(block.kernel)
    original = read_plan(block.kernel, grid, floating=True) if plan.coalesced else ()
    aliases = index_preparation_scopes(original) if plan.coalesced else None
    names = {node.attr('name'): i for i, node in enumerate(plan.computation.kernel.inputs)}
    guards = []
    for read in ordered_reads(plan):
        source_scopes = aliases.get(_value_key(read), ()) if aliases is not None else (read.scope,)
        clauses = [clause for scope in source_scopes for clause in scopes.get(scope, [()])]
        if any(name not in names for clause in clauses for name, _ in clause):
            guards.append(None)
            continue
        clauses = simplify(clauses)
        guards.append(None if clauses is None else
                      tuple(tuple((names[name], value) for name, value in clause) for clause in clauses))
    return replace(plan, preparation_guards=tuple(guards)) if any(g is not None for g in guards) else plan


def expression(clauses, computation_index):
    terms = [' && '.join(
        f'(*(const uint8_t *)stages[{computation_index}].value.inputs[{index}] {"!=" if value else "=="} 0)'
        for index, value in clause) for clause in clauses]
    return ' || '.join('(' + term + ')' for term in terms) or '0'
