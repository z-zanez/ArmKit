"""Compiler-owned policy for owner-local, explicit-approximation FP32 streams."""
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class _Replay:
    suppressed: bool = False
    historical: bool = False


_replay = ContextVar('fp32_column_layout_replay', default=None)


def permits_wide_bank(product, consumers):
    replay = _replay.get()
    if replay is not None and replay.historical:
        return True
    pending = [product]
    visited = {product}
    while pending:
        current = pending.pop()
        for user in consumers.get(current, ()):
            if user in visited:
                continue
            if user.op == 'exp' and dict(user.attrs).get('approximation') == 'nonpositive-linear':
                return True
            if user.op == 'after':
                if user.args[1] is not current:
                    continue
            elif user.op not in {'add', 'sub', 'mul', 'div', 'neg', 'min', 'max', 'sum',
                                 'cast', 'reshape', 'transpose', 'broadcast_to', 'select'}:
                continue
            visited.add(user)
            pending.append(user)
    if replay is not None:
        replay.suppressed = True
    return False


def validate_column_layout(validate, bundle):
    """Older bundles may record a wide bank enabled by an independent map."""
    replay = _Replay()
    token = _replay.set(replay)
    try:
        try:
            return validate(bundle)
        except ValueError:
            if not replay.suppressed:
                raise
        replay.historical = True
        return validate(bundle)
    finally:
        _replay.reset(token)


def private_map_budget(kernel, target, *, automatic):
    """Only large, explicitly approximated maps amortize private capture setup."""
    from math import prod
    from .resources import current_resources

    resources = current_resources()
    if (not automatic or resources is None or resources.target != target
            or not resources.cache_bytes or not _supported(kernel, target)):
        return None
    # The producer, normalized weights, reduction and downstream accesses
    # compete for the same private cache. Keep small maps on the plain path.
    threshold = (resources.cache_bytes + 3) // 4
    return threshold if any(
        node.op == 'exp' and len(node.shape) == 2 and prod(node.shape) * 4 >= threshold
        and dict(node.attrs).get('approximation') == 'nonpositive-linear'
        for node in kernel.semantic_nodes) else None


def eligible(kernel, target, *, automatic, domain_axes):
    return bool(automatic and domain_axes and _supported(kernel, target))


def _supported(kernel, target):
    nodes = kernel.semantic_nodes
    matrices = [n for n in nodes if n.op in ('matmul', 'batched_matmul')]
    return bool(target.sve_bits == target.sme_bits == 512
                and 'sme-fa64' in target.features and matrices
                and all(a.dtype.value == 'f32' for n in matrices for a in n.args)
                and any(n.op == 'exp' and dict(n.attrs).get('approximation') == 'nonpositive-linear' for n in nodes))


def map_factor(width, lanes):
    # A narrow producer has at most two vector panels. Deeper lookahead adds
    # prologue/epilogue work there; wider producers amortize four pending maps.
    # Both choices bound live values without retaining four RHS vectors/map.
    return 2 if width <= 2 * lanes else 4
