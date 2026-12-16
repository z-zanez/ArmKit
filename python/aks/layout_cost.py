"""Bounded private-layout refinement using actual active preparation volumes."""
from dataclasses import replace

from .composition_layout import _layout_stages
from .composition_preparation import _inspect_composition_preparations
from .representation_work import representation_work


def relayout(plan, layouts, compiler):
    """Reinspect storage and lowering without changing graph stages or public ABI."""
    stages = _layout_stages(plan.kernel, plan.stages, layouts)
    estimate = compiler.inspect_group(plan.group, schedules=tuple(s.schedule for s in stages),
        backend=plan.backend, target=plan.target, workers=plan.estimate.workers)
    return replace(plan, stages=stages, estimate=estimate, column_major=layouts)


def refine_layout(plan, layouts, inputs, outputs=None, *, compiler, shared=False):
    """Drop costly column demands, retaining all original layouts as alternatives.

    The resource vector is not a latency prediction. Each accepted move reduces
    active preparation volume/count without increasing reserved workspace. The
    caller must retain ordinary layouts and measure complete native calls.
    """
    layouts = tuple(layouts)
    if inputs is None or compiler is None or not 2 <= len(layouts) <= 16:
        return None
    cache = {}

    def inspect(selected):
        if selected not in cache:
            try:
                current = relayout(plan, selected, compiler)
                facts = _inspect_composition_preparations(current, inputs,
                    outputs=outputs, compiler=compiler, hoist_single=shared)
                work = representation_work(current, facts, shared=shared)
                capacity = facts.workspace_bytes if shared else current.workspace_bytes
                row = dict(layout=selected, workspace_bytes=capacity,
                           work=work.to_dict())
                cache[selected] = row if work.production_bytes is not None else None
            except (ValueError, NotImplementedError):
                cache[selected] = None
        return cache[selected]

    initial = inspect(layouts)
    if initial is None:
        return None
    chosen, best = layouts, initial
    from .composition_producers import layout_peers
    # Two deterministic sweeps bound compilation-time work to 1 + 2*N probes.
    for _ in range(2):
        changed = False
        for peers in tuple(layout_peers(plan.stages, chosen)):
            trial = tuple(i for i in chosen if i not in peers)
            row = inspect(trial)
            if row is None or row['workspace_bytes'] > best['workspace_bytes']:
                continue
            old = (best['work']['production_bytes'], best['work']['preparation_executions'])
            new = (row['work']['production_bytes'], row['work']['preparation_executions'])
            if new < old or (shared and new == old and row['workspace_bytes'] < best['workspace_bytes']):
                chosen, best, changed = trial, row, True
        if not changed:
            break
    if not chosen or chosen == layouts:
        return None
    result = dict(layout=chosen, initial=initial, selected=best,
                probes=len(cache), max_probes=1+2*len(layouts),
                scope='bound-active-preparation-volume; not predicted latency')
    if shared:
        result['scope'] = 'bound-shared-production-and-total-fallback-capacity; not predicted latency'
        result['shared'] = True
    return result


def layout_tradeoffs(plan, choices, inputs, outputs=None, *, compiler=None):
    """Use the remaining existing layout slot; never discard prior candidates."""
    if len(choices) != 1:
        return choices
    candidate = refine_layout(plan, choices[0], inputs, outputs, compiler=compiler)
    if candidate is None:
        return choices
    return (*choices, candidate['layout'])
