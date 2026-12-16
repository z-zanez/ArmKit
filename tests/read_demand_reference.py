"""Reference model for historical read-demand regression comparisons."""
from dataclasses import dataclass
import math

from aks.access_analysis import AccessAnalysis
from aks.expression_work import expression_work
from aks.partition import POINTWISE


@dataclass(frozen=True)
class ReadDemand:
    node: object
    view: object
    regions: tuple
    complete: bool

    @property
    def single_pass(self):
        return len(self.regions) == 1 and self.complete


def read_demands(kernel):
    """Count complete input-view traversals across pure evaluation regions.

    Separate reductions and outputs conservatively remain separate regions,
    even if a backend later shares their traversal. Broadcast inputs may be
    loaded repeatedly within a region and are not complete single-pass reads.
    """
    access = AccessAnalysis()
    views = {node: access.view(node) for node in kernel.nodes}
    views = {node: view for node, view in views.items() if view is not None}
    reductions = tuple(node for node in kernel.nodes if node.op in {'sum', 'min', 'max'})
    allowed = POINTWISE - {'after'}
    if any(node not in views and node.op not in allowed | {'constant', 'arange', 'sum', 'min', 'max'}
           for node in kernel.nodes):
        return ()
    roots = tuple(node.args[0] for node in reductions) + kernel.outputs
    users = {node: [] for node in views}
    complete = dict.fromkeys(views, True)
    for index, root in enumerate(roots):
        if any(type(dim) is not int for dim in root.shape):
            return ()
        work = expression_work(((root,),), boundaries=reductions, leaves=views)
        for node in views:
            if work.evaluations[node]:
                users[node].append(index)
                complete[node] &= node.shape == root.shape and math.prod(node.shape) > 0
    return tuple(ReadDemand(node, view, tuple(users[node]), complete[node])
                 for node, view in views.items() if users[node])


def single_pass_views(kernel):
    return tuple(demand.node for demand in read_demands(kernel) if demand.single_pass)
