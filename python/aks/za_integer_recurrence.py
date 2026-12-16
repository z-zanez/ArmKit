"""Fold private counted integer recurrences without a per-iteration ZA merge."""


def configure(region, registers, *, enabled=True):
    if not enabled:
        return
    from .loop_invariants import invariant_values

    states = [int(n.attr('name')[6:]) for n in region.inputs
              if n.op == 'input' and n.attr('name').startswith('state_')]
    leaders = tuple(range(max(states, default=-1) + 1))
    invariant = invariant_values(region.nodes, leaders, set(leaders))
    # The enclosing residency proof already establishes private additive state,
    # no intermediate observers, and disjoint tiles for every matrix product.
    for entry in registers.entries:
        if (entry.integer and entry.product.args[0].shape[-1]
                and all(a in invariant for a in entry.product.args)):
            entry.fold_integer = True
            entry.reuse_product = True
            # The initial state remains in its existing workspace slot. Its ZA
            # tiles can hold the product itself; no second tile bank is needed.
            entry.partials = entry.tiles


def can_collapse(registers, nodes, live):
    """Execute a completely private integer recurrence body at most once."""
    from .loop_invariants import _PURE

    return (registers.states == frozenset(live)
            and all(e.fold_integer for e in registers.entries)
            and all(n.op in _PURE | {'input', 'matmul'}
                    and not (n.op == 'div' and not n.dtype.floating) for n in nodes))
