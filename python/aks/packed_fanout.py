"""Bounded shared packed-producer alternatives for ordinary composition tuning."""
from dataclasses import replace
import json


def packed_operand_alternatives(plan, kernel, compiler, target, pool, inputs, outputs):
    from .auto_schedule import SchedulePlan
    from .composition_preparation import _inspect_composition_preparations, _preparation_estimate
    from .sme_operand_fusion import shared_operands
    from .transforms import common_subexpressions
    from .tuning import TuningConfig, _composition_plan
    if inputs is None or pool is None or not shared_operands(common_subexpressions(kernel)):
        return plan
    report = plan.report
    seen, rows = set(), []
    for row in report['candidates']:
        config = TuningConfig.from_dict(row['configuration'])
        partition = config.partition
        if (row['status'] not in ('eligible','workspace-skipped') or partition is None
                or partition.column_major or config.schedule.threads != 1
                or partition.vector_schedule.threads != 1):
            continue
        choice = replace(config,partition=replace(partition,reuse_preparations=True,
            _reuse_scratch=False,_bounded_preparation=False,_pack_fanout=True))
        key = json.dumps(choice.to_dict(),sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        try:
            composition = _composition_plan(choice,compiler,kernel,target,pool)
            preparation = _inspect_composition_preparations(composition,inputs,outputs=outputs,
                hoist_single=True,compiler=compiler)
            programs = dict(preparation.programs)
            shared = [group for group in preparation.layout.groups if len(group.consumers)>1
                and dict(programs[group.source[0]][0].preparations[group.source[1]].layout)
                    .get('kind') in ('computed-vector','computed-words')]
            if not shared:
                continue
            estimate = _preparation_estimate(preparation,composition,compiler)
        except (ValueError,NotImplementedError):
            continue
        rows.append(dict(configuration=choice.to_dict(),estimate=estimate.to_dict(),
            stages=len(composition.stages)+len(preparation.layout.groups),
            saved_preparation_executions=preparation.saved_preparation_executions,
            shared_computed_operands=len(shared),
            status='eligible' if estimate.workspace_bytes<=report['workspace_limit'] else 'workspace-skipped'))
    # Keep one complete representative per pipeline family, never all combinations.
    families = {}
    for row in rows:
        if row['status']=='eligible':
            key = row['configuration']['schedule'].get('k_pipeline',False)
            families.setdefault(key,[]).append(row)
    selected = [min(family,key=lambda r:r['estimate']['workspace_bytes']) for _,family in sorted(families.items())]
    if not selected:
        return plan
    reference_end = next((i+1 for i,row in enumerate(report['candidates'])
                          if row['status']=='eligible'),len(report['candidates']))
    position = next((i+1 for i,row in enumerate(report['candidates'])
                     if row['status']=='eligible' and 'partition' in row['configuration']),reference_end)
    report['candidates'][position:position] = selected
    partitions = report.get('expression_partitions',{})
    if partitions:
        partitions['candidates'] += len(selected)
    report['packed_operand_fanout'] = dict(version=1,max_candidates=2,candidates=len(selected),
        considered=len(rows),selection='lower-total-workspace-per-pipeline-family')
    return SchedulePlan(report)
