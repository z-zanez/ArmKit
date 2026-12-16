"""Conservative full-demand analysis for broadcast reduction reuse."""

import math
from .integer import INTEGER_OPS


_FULL_DEMAND = frozenset({
    'add', 'sub', 'mul', 'div', 'lt', 'gt', 'le', 'ge', 'eq', 'ne', 'cast', 'select',
    'logical_and', 'logical_or', 'logical_xor', 'logical_not',
    'exp', 'log', 'sqrt', 'tanh', 'sin', 'cos', 'floor', 'ceil', 'trunc', 'round_even', 'abs', 'maximum', 'minimum',
    'reshape', 'transpose', 'broadcast_to',
}) | INTEGER_OPS


def full_demand(nodes, *, barriers=frozenset()):
    """Propagate eager, full-tensor demand without crossing partial consumers.

    Do not cross indexing, masked access, another reduction, or a control
    boundary. Those consumers may evaluate only part of their operands.
    The caller invokes this separately inside each control-flow region.
    """
    consumers = {node: [] for node in nodes}
    for node in nodes:
        for argument in node.args:
            consumers[argument].append(node)
    demand = {}
    for node in reversed(nodes):
        users = consumers[node]
        size = math.prod(node.shape)
        if not size or any(user.op not in _FULL_DEMAND or user.op in barriers
                           or demand[user] is None for user in users):
            demand[node] = None
        else:
            demand[node] = max((demand[user] for user in users), default=size)
    return demand


def reused_reductions(nodes):
    """Select reductions broadcast through eager, full-tensor consumers only."""
    demand = full_demand(nodes)
    return frozenset(node for node in nodes
                     if node.op in {'sum', 'max', 'min'}
                     and node.args[0].shape[node.attr('axis')] > 1
                     and demand[node] is not None
                     and demand[node] > math.prod(node.shape))
