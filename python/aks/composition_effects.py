"""Materialize effect boundaries without hoisting checks out of lazy regions."""

from dataclasses import replace

from .control_flow import conditional_key, loop_key, while_key
from .ir import Kernel, input_tensor
from .ir import as_tensor
from .source_memory import MEMORY_OPS, is_reference


_REGIONS = {'conditional_result': conditional_key, 'loop_result': loop_key, 'while_result': while_key}
_MATRICES = {'matmul', 'batched_matmul', 'block_scaled_matmul'}


def partition_effects(kernel, compiler, target, matrix_schedule, vector_schedule, backend):
    """Return legal stages and explicit edges for a DAG containing checked effects.

    Structured regions remain single vector stages: their assertions must stay
    lazy and all live results share one execution. Matrix stages outside those
    regions use the same SME lowering as ordinary expression composition.
    """
    from .composition import ExpressionStage
    from .assertions import assertion_messages

    assertion_messages(kernel)

    indices = {node: i for i, node in enumerate(kernel.nodes)}
    ancestors, families = {}, {}
    for node in kernel.nodes:
        ancestors[node] = {node}.union(*(ancestors[arg] for arg in node.args))
        if node.op in _REGIONS:
            key = node.op, _REGIONS[node.op](node)
            families.setdefault(key, []).append(node)
    siblings = {node: tuple(family) for family in families.values() for node in family}
    gates = {node: set() for node in kernel.nodes}
    for node in kernel.nodes:
        if node.op not in {'after', 'assertion'}:
            continue
        token, value = node.args
        # A check may depend on already computed values. Do not make those
        # values wait for the check itself, or split a region's sibling results.
        prerequisites = ancestors[token] | {sibling for ancestor in ancestors[token]
                                             for sibling in siblings.get(ancestor, ())}
        for guarded in ancestors[value] - prerequisites:
            if not is_reference(guarded) and guarded.op not in {'input', 'constant'} and token not in siblings.get(guarded, ()):
                gates[guarded].add(token)

    stages, edges, materialized, producers = [], set(), {}, {}
    input_ids = {node.attr('name'): indices[node] for node in kernel.inputs}
    names = set(input_ids)
    visited, visiting = set(), set()

    def rewrite(outputs):
        memo = dict(materialized)

        def visit(node):
            if node not in memo:
                if node.op == 'after':
                    memo[node] = visit(node.args[1])
                elif node.op == 'memory_token' and node.args[0] in materialized:
                    # The explicit stage edge carries the effect dependency; do
                    # not reconstruct the update to produce its zero-valued token.
                    memo[node] = as_tensor(0, 'i32')
                else:
                    memo[node] = replace(node, args=tuple(visit(arg) for arg in node.args))
            return memo[node]

        return Kernel(kernel.name + '_stage_' + str(len(stages)), tuple(visit(node) for node in outputs),
                      locations=kernel.locations)

    def dependencies(outputs):
        found, done = set(), set()

        def visit(node):
            if node in done:
                return
            done.add(node)
            if node in producers:
                found.add(producers[node])
                return
            for child in (*node.args, *gates[node]):
                visit(child)

        for node in outputs:
            visit(node)
        return found

    def publish(outputs, schedule):
        outputs = tuple(node for node in outputs if node not in materialized)
        if not outputs:
            return
        required = dependencies(outputs)
        child = rewrite(outputs)
        compiler.inspect(child, schedule=schedule, target=target, backend=backend)
        index = len(stages)
        edges.update((previous, index) for previous in required)
        stages.append(ExpressionStage(child, schedule,
            tuple((node.attr('name'), input_ids[node.attr('name')]) for node in child.inputs),
            tuple(indices[node] for node in outputs)))
        for node in outputs:
            name = '_aks_value_' + str(indices[node])
            while name in names:
                name += '_'
            names.add(name)
            input_ids[name] = indices[node]
            materialized[node] = replace(input_tensor(name, node.shape, node.dtype),
                                         source=replace(node.source, regions=()))
            producers[node] = index

    def operand_base(node):
        # Guards are ordering constraints, not reasons to copy an input view.
        while node not in materialized and node.op in {'after', 'transpose', 'index'}:
            node = node.args[1] if node.op == 'after' else node.args[0]
        return node

    def visit(node):
        if node in visited:
            return
        family = siblings.get(node, (node,))
        if any(item in visiting for item in family):
            raise ValueError('effect dependencies contain a cycle')
        visiting.update(family)
        for item in family:
            for gate in sorted(gates[item], key=indices.get):
                if gate not in family:
                    visit(gate)
            for arg in item.args:
                visit(arg)
        if node.op in _REGIONS:
            publish(family, vector_schedule)
        elif node.op == 'assertion' or node.op in MEMORY_OPS:
            publish((node,), vector_schedule)
        elif node.op in _MATRICES:
            for operand in node.args:
                base = operand_base(operand)
                if base.op not in {'input', 'constant'} and base not in materialized:
                    publish((base,), vector_schedule)
            schedule = (replace(matrix_schedule, bf16_mode='strict')
                        if node.args[0].dtype.value != 'bf16' else matrix_schedule)
            publish((node,), schedule)
        visited.update(family)
        visiting.difference_update(family)

    for root in kernel.outputs:
        visit(root)
    publish(tuple(dict.fromkeys(kernel.outputs)), vector_schedule)
    return tuple(stages), tuple(sorted(edges))
