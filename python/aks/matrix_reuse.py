"""Full-demand materialization of repeatedly evaluated matrix results."""

import math

from .integer import INTEGER_OPS
from .reduction_reuse import _FULL_DEMAND


_PRODUCTS = frozenset({'matmul', 'batched_matmul'})
_EAGER = _FULL_DEMAND - INTEGER_OPS
_PURE = _EAGER | _PRODUCTS | {'input', 'constant', 'constant_table', 'arange', 'index'}


def reused_matrix_products(nodes):
    """Cut repeated contraction work without hoisting across partial/effect uses.

    Demand counts scalar evaluations, not time or hardware instructions. A
    materialized result resets downstream demand to one full evaluation before
    propagating to its operands. Invocations are local to one control region.
    """
    if any(node.op not in _PURE for node in nodes):
        return frozenset()
    consumers = {node: [] for node in nodes}
    for node in nodes:
        for argument in node.args:
            consumers[argument].append(node)
    demand, selected = {}, set()
    for node in reversed(nodes):
        size, users = math.prod(node.shape), consumers[node]
        if not size or any(user.op not in _EAGER | _PRODUCTS or demand[user] is None
                           for user in users):
            demand[node] = None
            continue
        visits = []
        for user in users:
            if user.op in _PRODUCTS:
                extent = user.args[0].shape[-1]
                if not extent:
                    break
                visits.append(demand[user] * extent)
            else:
                visits.append(demand[user])
        else:
            count = max(visits, default=size)
            if node.op in _PRODUCTS and node.args[0].shape[-1] > 1 and count > size:
                selected.add(node)
                count = size
            demand[node] = count
            continue
        demand[node] = None
    return frozenset(selected)
