"""Discover row retention from repeated expression work, without intrinsic seeds."""
from .partition import POINTWISE
from .sve_row_cache import preferred_cached_rows
from .sve_row_cost import row_cache_work
from .sve_row_fusion import row_fusion_shape


def seed_expressions(lowerer):
    shape = row_fusion_shape(lowerer.kernel)
    if (shape is None or not all(shape) or len(lowerer.kernel.nodes) > 256
            or not preferred_cached_rows(lowerer, ())
            or any(n.op in {'transpose', 'reshape', 'index'} or
                   (n.op == 'sum' and dict(n.attrs).get('order') == 'reassociated')
                   for n in lowerer.kernel.nodes)):
        return ()
    candidates = tuple(n for n in reversed(lowerer.kernel.nodes)
                       if n.shape == shape and n.op in POINTWISE - {'after', 'broadcast_to'})
    if len(candidates) > 64:
        return ()
    selected = ()
    previous, _ = row_cache_work(lowerer, selected)
    original = previous
    arithmetic = POINTWISE - {'after', 'broadcast_to'}

    def score(work):
        # Logical scalar work units, not an estimate of hardware cycles. Charge
        # both retained loads and stores; native evidence validates this scope.
        return sum(work[op] for op in arithmetic) + work['input'] + work['cache_read'] + work['cache_write']

    for _ in range(2):
        winner, best = selected, previous
        for node in candidates:
            if node in selected:
                continue
            trial = (*selected, node)
            if not preferred_cached_rows(lowerer, trial):
                continue
            work, reads = row_cache_work(lowerer, trial)
            if not all(reads.values()):
                continue
            if score(work) < score(best):
                winner, best = trial, work
        if winner == selected:
            break
        selected, previous = winner, best
    saved = original - previous
    traffic = previous['cache_read'] + previous['cache_write']
    # Extra row traffic needs a margin: short cheap chains regressed on LX2.
    # These are conservative logical-work thresholds, not instruction latencies.
    arithmetic_saved = sum(saved[op] for op in arithmetic)
    costly_saved = sum(saved[op] for op in ('exp', 'log', 'tanh', 'sin', 'cos', 'sqrt', 'div'))
    if arithmetic_saved < 4 * traffic and costly_saved < 2:
        return ()
    return selected
