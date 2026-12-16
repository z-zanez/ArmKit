"""Expression evaluation work across caller-proven, ordered demand regions."""
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class ExpressionWork:
    evaluations: Counter
    reloads: dict
    stores: Counter
    lifetimes: dict


def expression_work(regions, retained=(), *, boundaries=(), leaves=(), edges=None):
    """Count DAG work without assuming an operator, dtype or machine cost.

    A region evaluates each demanded node once. Retained values become reusable
    only after a complete region; boundaries are already available values whose
    producers are outside this analysis. Leaves count as demanded values but
    their operands are not traversed, for example an affine input-view frontier.
    Optional edges project caller-proven data dependencies, excluding already
    completed ordering tokens without treating their operations as pure.
    The caller proves common coordinates,
    complete demand, purity and the ordering of regions.
    Retained lifetimes are inclusive region indices, from the producer store
    to the final actual reload; cached parents hide their operand lifetimes.
    """
    retained = tuple(retained)
    selected, ready, boundaries = set(retained), set(), set(boundaries)
    leaves = set(leaves)
    evaluations, stores, reloads = Counter(), Counter(), dict.fromkeys(retained, 0)
    lifetimes = {}
    for region, roots in enumerate(regions):
        visited, produced = set(), set()
        pending = [(node, False) for node in reversed(tuple(roots))]
        while pending:
            node, finish = pending.pop()
            if finish:
                evaluations[node] += 1
                if node in selected:
                    produced.add(node)
                    stores[node] += 1
                    lifetimes[node] = (region, region)
                continue
            if node in visited or node in boundaries:
                continue
            visited.add(node)
            if node in ready:
                reloads[node] += 1
                lifetimes[node] = (lifetimes[node][0], region)
                continue
            pending.append((node, True))
            if node not in leaves:
                operands = node.args if edges is None else edges.get(node, node.args)
                pending.extend((arg, False) for arg in reversed(operands))
        ready.update(produced)
    return ExpressionWork(evaluations, reloads, stores, lifetimes)
