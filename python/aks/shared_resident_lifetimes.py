"""Closed ZA lifetimes after shared/private address relocation."""
from dataclasses import replace


def compose(plan, target):
    """Keep shared preparation and worker-private storage ownership unchanged.

    Only the relocated consumer is transformed; prepared values remain
    invocation/domain-owned and ZA ends
    at each program boundary. FA64, closed captures and ordered entry/tail
    legality are checked by the existing lifetime composer.
    """
    if plan is None or not plan.resident_products or plan.resident_lifetimes:
        return plan
    program = plan.computation
    if (program.workspace_references or program.workspace_plan is not None
            or len(program.internal_inputs) != 1
            or program.internal_inputs[0].name != '_aks_shared_packed'
            or program.workspace_bytes + plan.domain_bytes != plan.private_stride):
        return plan
    from .za_stream_lifetimes import lower
    from .vector_phases import walk
    candidate = lower(program, target, peel_entry=True, bfloat_preparation=True)
    if not any(i.attrs.get('retained_lifetime') for i in walk(candidate.body)):
        return plan
    return replace(plan, computation=candidate, resident_lifetimes=True)


def select(plan, target):
    """Apply the qualified composition after shared layout/budget selection.

    The preceding product-reuse and packing policy already establishes the
    amortized recurrence. No shape table, extra storage or public knob is added.
    Unsupported vector lengths retain the preceding numerical sources.
    """
    if getattr(target, 'sve_bits', None) != 512 or getattr(target, 'sme_bits', None) != 512:
        return plan
    return compose(plan, target)
