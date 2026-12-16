"""Export an early mapped product directly into a proven final state update."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class Frontier:
    groups: tuple
    start: int
    outputs: tuple
    excluded: frozenset
    destinations: tuple
    snapshots: frozenset


@contextmanager
def frontier(driver, groups, start, outputs, *, excluded, destinations):
    previous = getattr(driver, 'mapped_epilogue_frontier', None)
    driver.mapped_epilogue_frontier = Frontier(tuple(groups), start, tuple(outputs),
        frozenset(excluded), tuple(dict(destinations).items()), frozenset(driver.materialized))
    try:
        yield
    finally:
        driver.mapped_epilogue_frontier = previous


def lower(driver, product):
    from . import region_epilogue as epilogue
    from .lowering_decisions import record
    def decline(reason):
        record(driver, 'mapped_epilogue', product, reason)
        return None
    current = (getattr(driver, 'streamed_bfloat_current', None)
               or getattr(driver, 'streamed_fp32_current', None))
    context = getattr(driver, 'mapped_epilogue_frontier', None)
    if not getattr(driver, 'mapped_epilogues_enabled', False):
        return None
    if context is None or current is None or current[0] is not product:
        return decline('no-active-mapped-frontier')
    if not getattr(driver, 'domain_axes', ()):
        threshold = getattr(driver, 'private_map_threshold', None)
        if threshold is None or prod(current[1].shape) * 4 < threshold:
            return decline('private-map-below-cache-budget')
    if driver.row_epilogue is not None:
        return decline('row-epilogue-already-active')
    groups, start = context.groups, context.start
    position = next((i for i, group in enumerate(groups)
                     if len(group) == 1 and group[0] is product), None)
    if position is None or position <= start:
        return decline('product-not-after-current-group')
    pending = {node for group in groups[start:] for node in group}

    def completed(token):
        if token in current or token in driver.filling_materialized:
            return False
        if token in driver.region_values or token.op in {'constant', 'memory_anchor'}:
            return True
        if token in context.snapshots and token not in pending:
            return True
        if token.op == 'memory_token':
            return completed(token.args[0])
        return token.op == 'after' and all(completed(a) for a in token.args)

    pure = epilogue._POINTWISE | {'reshape', 'transpose', 'cast', 'input',
                                  'constant', 'arange', 'axis_extent'}
    if any(node.op not in pure and not (node.op == 'after' and completed(node.args[0]))
           for group in groups[start + 1:position] for node in group):
        return decline('intervening-effect-or-nonpointwise-group')
    # Only the planner sees this order. The independent sum remains in the
    # existing stream; its unfinished value must never become an export leaf.
    moved = (*groups[:start], (product,),
             *(group for i, group in enumerate(groups[start + 1:], start + 1) if i != position))
    plan = epilogue.plan_epilogue(driver, moved, start, context.outputs, context.excluded)
    if plan is None:
        return decline('no-compatible-export-plan')
    known = {}

    def ready(node):
        if node in known:
            return known[node]
        known[node] = False
        if node in current or node in driver.filling_materialized:
            return False
        if node in driver.region_values or node.op in {'constant', 'arange', 'axis_extent'}:
            result = True
        elif node.op == 'after':
            result = completed(node.args[0]) and ready(node.args[1])
        elif node in context.snapshots and node not in pending:
            result = True
        else:
            result = node.op in epilogue._POINTWISE | {'reshape', 'transpose', 'cast'} and all(ready(a) for a in node.args)
        known[node] = result
        return result

    if not all(ready(node) for node in plan.leaves.values()):
        return decline('capture-not-ready')
    if any(set(group) & plan.selected and not set(group) <= plan.selected for group in groups):
        return decline('partially-selected-group')
    # Use the actual early frontier, including the unfinished reduction, for
    # final-read analysis. Moving the proof to the product would miss readers.
    inplace = epilogue.terminal_state_destinations(driver, plan, groups, start,
                                                  context.outputs, context.destinations)
    if not inplace:
        return decline('no-terminal-inplace-destination')
    body = []
    plan.prepare(driver, body, inplace, inplace=inplace)
    old = driver.materialized.get(product)
    previous = getattr(driver, 'mapped_epilogue_active', False)
    driver.materialized[product] = plan.output_slot
    driver.row_epilogue, driver.mapped_epilogue_active = plan, True
    try:
        body += driver.materialize_matrix(product)
    finally:
        driver.row_epilogue = None
        driver.mapped_epilogue_active = previous
        if product not in plan.exports:
            driver.materialized.pop(product, None)
        elif old is not None:
            driver.materialized[product] = old
    driver.streamed_matrix_products.update(plan.selected)
    record(driver, 'mapped_epilogue', product)
    return body
