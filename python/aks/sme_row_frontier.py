"""Choose a common pointwise value at the mandatory completed-row export."""
from dataclasses import replace
from types import SimpleNamespace


def consumer_graph(kernel, producer):
    from .ir import Kernel, input_tensor
    names = {node.attr('name') for node in kernel.inputs}
    name = '_aks_row_product'
    while name in names:
        name += '_'
    proxy = input_tensor(name, producer.shape, producer.dtype)
    memo = {producer: proxy}
    def visit(node):
        if node not in memo:
            args = tuple(visit(arg) for arg in node.args)
            memo[node] = node if args == node.args else replace(node, args=args)
        return memo[node]
    return Kernel(kernel.name, tuple(visit(node) for node in kernel.outputs)), proxy, memo


def automatic_frontier(lowerer):
    """Qualified repeated-exp/log policy, accounting for existing row caches.

    Demand regions share the production row schedule. Combining all public
    outputs into one region is conservative with respect to output-scan fusion.
    A math expression already retained in the row cache does not count as
    repeated evaluation. No timing is predicted by these structural counts.
    """
    from .expression_work import expression_work
    from .schedule import Schedule
    from .sve_row_cache import cached_row_nodes, expression_nodes
    from .sve_row_schedule import row_reduction_groups
    # This policy is qualified for 512-bit SME row exports. Other vector
    # lengths retain the preceding path until their execution costs are tested.
    if lowerer.lanes != 16:
        return lowerer.dot
    frontier = pointwise_frontier(lowerer)
    if frontier is lowerer.dot:
        return frontier
    graph, _, replacements = consumer_graph(lowerer.kernel, lowerer.dot)
    facts = SimpleNamespace(kernel=graph, lanes=lowerer.lanes, materialized={},
        schedule=Schedule(matrix_engine='sve', tile=(1, 2*lowerer.lanes, 1),
                          math_mode=lowerer.schedule.math_mode))
    groups = row_reduction_groups(facts)
    retained = cached_row_nodes(facts, demand=False, peak=False, cost=False)
    reductions = tuple(n for n in graph.nodes if n.op in {'sum', 'min', 'max'})
    regions = [tuple(node.args[0] for node in group) for group in groups]
    regions.append(graph.outputs)
    work = expression_work(regions, retained, boundaries=reductions)
    common = replacements[frontier]
    for node, count in work.evaluations.items():
        if (count > 1 and node.op in {'exp', 'log'}
                and common in expression_nodes((node,))):
            return frontier
    return lowerer.dot


def export_frontier(lowerer, *, enabled=None):
    # Explicit booleans are internal reproducer controls, not schedule knobs.
    if enabled is None:
        return automatic_frontier(lowerer)
    return pointwise_frontier(lowerer) if enabled else lowerer.dot


def pointwise_frontier(lowerer):
    product = lowerer.dot
    nodes = lowerer.kernel.nodes
    # Restrict the expression moved under matrix streaming to cheap operations
    # already handled by the row evaluator. Reductions and approximation/math
    # routines keep their existing execution and FP32 rounding boundaries.
    allowed = {'add', 'sub', 'mul', 'abs', 'cast', 'broadcast_to', 'select',
               'lt', 'le', 'gt', 'ge', 'eq', 'ne'}
    uses = {node: [] for node in nodes}
    for node in nodes:
        for arg in node.args:
            uses[arg].append(node)
    outputs = set(lowerer.kernel.outputs)
    dependent, movable = {product: True}, {product: True}
    for node in nodes:
        if node is product:
            continue
        dependent[node] = any(dependent.get(arg, False) for arg in node.args)
        movable[node] = (node.op in {'input', 'constant'} or
            (node.op in allowed and all(movable.get(arg, False) for arg in node.args)))
    # A candidate must cut every path from the product to public consumers.
    # A raw-product output or a bypassing branch therefore rejects that cut.
    def closed(candidate):
        seen, pending = set(), [product]
        while pending:
            node = pending.pop()
            if node is candidate or node in seen:
                continue
            seen.add(node)
            if node in outputs or not uses[node]:
                return False
            pending.extend(uses[node])
        return True
    candidates = [node for node in nodes if node is not product and dependent[node]
                  and movable[node] and node.shape == product.shape
                  and node.dtype.value == 'f32']
    for node in reversed(candidates):
        if closed(node):
            return node
    return product
