"""Use proved shared-read invariance only for private product residency."""


def extend(lowerer, region, invariant, *, enabled=None):
    """Bridge shared-layout proofs without treating arbitrary reads as pure.

    This candidate is deliberately separate from generic loop-invariant
    materialization. Shared-grid planning has already proved immutable buffers,
    bounds and ordering; iteration-dependent read domains do not qualify.
    Product reuse changes neither the read stages nor the ordered state merge.
    """
    if enabled is None:
        enabled = getattr(lowerer, 'retain_shared_products', False)
    records = getattr(lowerer, 'shared_reads', {})
    scope = getattr(lowerer, 'shared_loop_scope', None)
    if not enabled or not records or scope is None:
        return invariant
    return _extend(region, invariant, records, scope)


def _extend(region, invariant, records, scope):
    """Use the same dependency proof for search eligibility and allocation."""
    from .ir import Kernel
    from .loop_invariants import _PURE
    seeds = {node for node in region.nodes if node.op == 'memory_read'
             and (record := records.get((scope, Kernel('shared_read', node).digest))) is not None
             and not record.iteration}
    if not seeds:
        return invariant
    # Never infer an effect proof from the presence of an unrelated shared
    # read. Keep this bridge closed to loops with writes or control effects.
    if any(node.op in {'memory_write', 'assertion', 'conditional_result', 'while_result', 'loop_result'}
           or node.op.startswith('atomic_') for node in region.nodes):
        return invariant
    stable = set(invariant)
    for node in region.nodes:
        if node in seeds:
            stable.add(node)
        elif node.op == 'after' and node.args[1] in stable:
            # Tokens order already-proved reads; they are not matrix values.
            stable.add(node)
        elif (node.op in _PURE and all(arg in stable for arg in node.args)
              and not (node.op == 'div' and not node.dtype.floating)):
            stable.add(node)
    return frozenset(stable)


def may_retain(kernel, reads):
    """Skip candidate lowering only when flat source loops have no stable product.

    This is an eligibility filter, not a ZA allocation or profitability proof.
    Unrecognized/rewritten scopes and nested control flow keep the full search.
    A shared weight alone does not make a changing-state matrix product stable.
    """
    from .control_flow import loop_region
    from .ir import Kernel
    from .loop_invariants import invariant_values

    if any(n.op in {'conditional_result', 'while_result'} for n in kernel.nodes):
        return True
    loops = {n.attr('body'): n for n in kernel.nodes if n.op == 'loop_result'}
    records = {(r.scope, Kernel('shared_read', r.read).digest): r for r in reads}
    if any(r.scope not in loops for r in reads):
        return True
    for scope, loop in loops.items():
        region = loop_region(loop)
        if any(n.op in {'loop_result', 'conditional_result', 'while_result',
                        'batched_matmul', 'block_scaled_matmul'} for n in region.nodes):
            return True
        known = {Kernel('shared_read', n).digest for n in region.nodes if n.op == 'memory_read'}
        if any(key not in known for record_scope, key in records if record_scope == scope):
            return True
        leaders = tuple(range(loop.attr('state_count')))
        private = invariant_values(region.nodes, leaders, set(leaders))
        stable = _extend(region, private, records, scope)
        if any(n.op == 'matmul' and all(a in stable for a in n.args) for n in region.nodes):
            return True
    return False
