"""Joint lifetime and preparation choices for transformed compositions."""
from dataclasses import replace

from .tuning import _composition_plan


def joint_preparation_choices(config, composition, compiler, kernel, target, pool, inputs, outputs,
                              workspace_limit):
    """Compare complete storage contracts after a stage or representation change."""
    from .composition_preparation import (_inspect_composition_preparations,
                                          _preparation_estimate)
    from .sme_operand_fusion import shared_operands
    from .representation_work import representation_work, select_representation_alternatives
    if len(composition.stages) < 2:
        return ()
    baseline = composition.compilation_estimate.workspace_bytes
    choices = []
    reused = replace(composition, _reuse_scratch=True)
    preparation = None
    if inputs is not None:
        try:
            preparation = _inspect_composition_preparations(reused, inputs, outputs=outputs,
                hoist_single=True, compiler=compiler)
        except (ValueError, NotImplementedError):
            pass
    if reused.workspace_bytes < baseline:
        choice = replace(config, partition=replace(config.partition, _reuse_scratch=True))
        choices.append(dict(configuration=choice.to_dict(), estimate=reused.compilation_estimate.to_dict(),
            stages=len(reused.stages), saved_preparation_executions=0,
            representation_work=representation_work(reused, preparation).to_dict(),
            materialized_intermediates=len(reused.intermediate_ids)))
    if inputs is not None:
        # Reuse all-user/effect proofs after changes to representation or stages.
        plans = [(config, reused)]
        if shared_operands(composition.kernel):
            packed = replace(config, partition=replace(config.partition,
                _pack_fanout=True, reuse_preparations=True))
            try:
                packed_plan = _composition_plan(packed, compiler, kernel, target, pool)
            except (ValueError, NotImplementedError):
                pass
            else:
                plans.append((packed, replace(packed_plan, _reuse_scratch=True)))
        for choice, plan in plans:
            try:
                prepared = (preparation if plan is reused else
                    _inspect_composition_preparations(plan, inputs, outputs=outputs,
                        hoist_single=True, compiler=compiler))
                if prepared is None or not prepared.layout.groups:
                    continue
                estimate = _preparation_estimate(prepared, plan, compiler)
            except (ValueError, NotImplementedError):
                continue
            saved = prepared.saved_preparation_executions
            if estimate.workspace_bytes >= baseline and not saved:
                continue
            choice = replace(choice, partition=replace(choice.partition,
                reuse_preparations=True, _reuse_scratch=True))
            choices.append(dict(configuration=choice.to_dict(), estimate=estimate.to_dict(),
                stages=len(plan.stages)+len(prepared.layout.groups),
                saved_preparation_executions=saved,
                representation_work=representation_work(plan, prepared, shared=True).to_dict(),
                materialized_intermediates=len(plan.intermediate_ids)))
    return tuple(dict(row, considered=len(choices))
                 for row in select_representation_alternatives(choices, workspace_limit))
