"""Joint region-worker and packing choices without changing attention tiles."""
from dataclasses import replace

from .attention_backward import AttentionBackwardPlan
from .attention_preparation import _with_attention_preparations
from aks.program_preparation import _PackingVariant
from aks.tuning import _json


def _base(variant):
    return variant.base if isinstance(variant, _PackingVariant) else variant


def _region_worker_alternatives(variants, inputs, outputs, pool, *, reference_index=0):
    if not hasattr(getattr(pool, '_handle', None), 'aks_pool_view_create'): return variants
    if not any(_base(v).plan.workers > 1 for v in variants): return variants
    families = {}
    for index, variant in enumerate(variants):
        base = _base(variant)
        plan = base.plan
        forward = plan.forward if isinstance(plan, AttentionBackwardPlan) else plan
        # Region execution owns concurrency; explicit internally parallel tile
        # schedules must not be silently rescheduled by an outer worker choice.
        if (base.execution != 'regions' or forward.parallelism != 'regions' or
                any(s.schedule.threads != 1 for s in plan.kernels)):
            continue
        family = isinstance(variant, _PackingVariant)
        rank = (variant.workspace_bytes, index)
        if family not in families or rank < families[family][0]:
            families[family] = (rank, index, variant)
    identities = {_json(v.to_dict()) for v in variants}
    # Preserve the caller's confirmation reference index, then feature two
    # storage representatives and their twins within the default eight slots.
    selected = list(variants[:reference_index+1])
    seen = {_json(v.to_dict()) for v in selected}
    for _, _, variant in families.values():
        family = [variant]
        base = _base(variant)
        plan = base.plan
        budgets = tuple(dict.fromkeys(n for n in (plan.workers//2, plan.workers//4)
                                     if 1 <= n < plan.workers))
        for workers in budgets:
            reduced = (replace(plan, forward=replace(plan.forward, workers=workers))
                       if isinstance(plan, AttentionBackwardPlan) else replace(plan, workers=workers))
            candidate = replace(base, plan=reduced)
            if isinstance(variant, _PackingVariant):
                prepared = _with_attention_preparations((candidate,), inputs, outputs)
                if len(prepared) == 1: continue
                candidate = prepared[1]
            identity = _json(candidate.to_dict())
            if identity not in identities:
                family.append(candidate)
                identities.add(identity)
        for candidate in family:
            identity = _json(candidate.to_dict())
            if identity not in seen:
                selected.append(candidate)
                seen.add(identity)
    for variant in variants:
        identity = _json(variant.to_dict())
        if identity not in seen:
            selected.append(variant)
            seen.add(identity)
    return tuple(selected)
