"""Allocate persistent product tiles separately from recurrence and scratch ZA."""
from itertools import combinations
import math


def configure(lowerer, region, registers, *, enabled=True):
    if not enabled:
        return
    from .loop_invariants import invariant_values

    entries = registers.entries
    # Only immutable captures qualify here. Passthrough states are deliberately
    # excluded: their alias leaders are not part of this allocation interface.
    states = [int(n.attr('name')[6:]) for n in region.inputs
              if n.op == 'input' and n.attr('name').startswith('state_')]
    leaders = tuple(range(max(states, default=-1) + 1))
    invariant = invariant_values(region.nodes, leaders, set(leaders))
    private_invariant = invariant
    from .shared_product_reuse import extend
    invariant = extend(lowerer, region, invariant)
    candidates = []
    lanes = lowerer.target.sme_bits // 32
    for index, entry in enumerate(entries):
        a, b = entry.product.args
        if not a.shape[-1] or a not in invariant or b not in invariant:
            continue
        # Integer recurrences use their separate direct-accumulation planner.
        if entry.integer:
            continue
        candidates.append(index)

    occupied = {tile for e in entries for tile in e.tiles}
    capacity = 4
    if lowerer.block_plan is not None:
        resources = lowerer.block_plan.resources
        capacity = min(capacity, resources.za_bytes // (lanes * lanes * 4))
    free = sorted(set(range(capacity)) - occupied)
    best, score = (), 0
    # At most four resident accumulator entries exist. Enumerate legal tile
    # partitions rather than use a matrix-size lookup or greedy shared scratch.
    for count in range(1, len(candidates) + 1):
        for choice in combinations(candidates, count):
            temporary = max((len(e.tiles) for i, e in enumerate(entries)
                             if i not in choice and not e.integer), default=0)
            needed = sum(len(entries[i].tiles) for i in choice) + temporary
            benefit = sum(math.prod(entries[i].product.shape) * entries[i].product.args[0].shape[-1]
                          for i in choice)
            if needed <= len(free) and benefit > score:
                best, score = choice, benefit
    if not best:
        return
    cursor = 0
    for i in best:
        entry = entries[i]
        entry.partials = tuple(free[cursor:cursor + len(entry.tiles)])
        entry.reuse_product = True
        entry.shared_product = any(a not in private_invariant for a in entry.product.args)
        cursor += len(entry.tiles)
    # Non-retained floating products may share temporary tiles, but none may
    # overwrite a product that survives the loop back edge.
    for i, entry in enumerate(entries):
        if i not in best and not entry.integer:
            entry.partials = tuple(free[cursor:cursor + len(entry.tiles)])
