"""Bounded representation alternatives selected by whole-call checked tuning."""


from .composition import ExpressionPartition
from .schedule import Schedule
from .shared_demand import propagate_shared_slices
from .transforms import common_subexpressions
from .tuning import TuningConfig, _composition_plan, _json
from .composition_resources import joint_preparation_choices as _joint_preparation_choices


def shared_demand_alternatives(plan, kernel, compiler, target, pool, inputs, outputs):
    from .auto_schedule import SchedulePlan
    if pool is None or not target.sve_bits or 'sve' not in target.features:
        return plan
    canonical = common_subexpressions(kernel)
    transformed = common_subexpressions(propagate_shared_slices(canonical))
    if transformed.to_dict(include_sources=False) == canonical.to_dict(include_sources=False):
        return plan
    report = plan.report
    vector = Schedule(matrix_engine='sve', tile=(1, 2*(target.sve_bits//32), 1),
                      output_layout=report['output_layout'], workspace_reuse=True)
    lanes = (target.sme_bits or target.sve_bits)//32
    rows, signatures, joint = [], set(), []
    # Reuse the established two composition geometries, not a Cartesian product
    # of representation, preparation, layout and worker switches.
    for width in (2, 4):
        matrix = Schedule(matrix_engine='sme', tile=(lanes, width*lanes, 32),
                          output_layout=report['output_layout'], bf16_mode=report['bf16_mode'])
        config = TuningConfig(matrix, report['backend'], ExpressionPartition(vector, _shared_demand=True))
        row = dict(configuration=config.to_dict())
        try:
            composition = _composition_plan(config, compiler, kernel, target, pool)
            estimate = composition.compilation_estimate
        except (ValueError, NotImplementedError) as error:
            row.update(status='unsupported', reason=str(error))
        else:
            signature = _json(dict(stages=[dict(kernel=s.kernel.to_dict(include_sources=False),
                schedule=s.schedule.to_dict(), inputs=s.inputs, outputs=s.outputs) for s in composition.stages],
                dependencies=composition.dependencies, workspace_bytes=composition.workspace_bytes))
            if signature in signatures:
                continue
            signatures.add(signature)
            row.update(estimate=estimate.to_dict(), stages=len(composition.stages),
                status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped')
            alternatives = _joint_preparation_choices(config, composition, compiler,
                kernel, target, pool, inputs, outputs, report['workspace_limit'])
            for combined in alternatives:
                combined['status'] = ('eligible' if combined['estimate']['workspace_bytes']
                                      <= report['workspace_limit'] else 'workspace-skipped')
                joint.append(combined)
        rows.append(row)
    previous = report['candidates']
    position = next((i+1 for i, row in enumerate(previous) if row['status'] == 'eligible'), len(previous))
    report['candidates'] = previous[:position] + rows + joint + previous[position:]
    report['shared_affine_demands'] = dict(version=1, max_candidates=2, candidates=len(rows),
        selection='whole-call-correctness-and-measurement', representation='closed-affine-demand')
    if joint:
        report['shared_affine_demands']['preparation_placements'] = dict(version=2,
            max_candidates=6, max_per_geometry=3, candidates=len(joint),
            selection='workspace-production-and-read-capacity-tradeoffs')
    return SchedulePlan(report)
