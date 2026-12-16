"""Reuse dominating pure while-condition results in the matching body."""

import json

from .loop_invariants import _PURE
from .types import serialize_value


_RESULTS = frozenset({'sum', 'max', 'min', 'argmax', 'argmin', 'cumsum'})


def shared_condition_values(condition, body, materialized):
    """Match exact expressions bound to the same private, current-state slots.

    Raw references, effects and nested regions are not proofs of equivalence.
    The caller only aliases results actually materialized before body entry.
    """
    expressions, values, available, shared = {}, {}, {}, {}
    for nodes, is_condition in ((condition, True), (body, False)):
        for node in nodes:
            if node.op == 'input' and node in materialized:
                key = ('snapshot', node.type, materialized[node])
            elif node.op in _PURE and all(arg in values for arg in node.args):
                if node.op == 'div' and not node.dtype.floating:
                    continue
                attrs = json.dumps(serialize_value(dict(node.attrs)), sort_keys=True)
                key = (node.op, node.type, tuple(values[arg] for arg in node.args), attrs)
            else:
                continue
            value = expressions.setdefault(key, len(expressions))
            values[node] = value
            if node.op not in _RESULTS:
                continue
            if is_condition:
                available.setdefault(value, node)
            elif value in available:
                shared[node] = available[value]
    return shared


def condition_materializations(nodes, shared):
    """Only force scalar reductions already fully demanded by the condition."""
    from .reduction_reuse import full_demand

    if not shared:
        return frozenset()
    demand = full_demand(nodes)
    return frozenset(source for source in shared.values()
                     if source.op in {'sum', 'max', 'min'}
                     and source.args[0].shape[source.attr('axis')] > 1
                     and demand[source] is not None)
