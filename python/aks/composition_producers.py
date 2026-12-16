"""Shared-work proof for a ready group of pure, same-shaped producers."""

from .expression_work import expression_work
from .partition import POINTWISE, _input_view


def shared_producer_group(kernel):
    """Require saved expression evaluations, not merely fewer runtime tasks.

    The caller supplies simultaneously ready producers, before publishing any
    of them. Common coordinates and pure expressions allow one evaluation
    region. Actual lowering and its complete workspace are checked separately.
    """
    outputs = kernel.outputs
    if (not 2 <= len(outputs) <= 8 or len(kernel.nodes) > 64
            or len(outputs[0].shape) != 2 or min(outputs[0].shape) <= 1
            or any(node.shape != outputs[0].shape for node in outputs)):
        return False
    allowed = (POINTWISE - {'after'}) | {'input', 'constant', 'transpose', 'index'}
    if any(node.op not in allowed for node in kernel.nodes):
        return False
    if any(node.op in {'transpose', 'index'} and not _input_view(node) for node in kernel.nodes):
        return False
    separate = expression_work(tuple((node,) for node in outputs))
    shared = expression_work((outputs,))
    return any(count > shared.evaluations[node] for node, count in separate.evaluations.items()
               if node.op in POINTWISE)


def layout_peers(stages, selected):
    """Keep a selected multi-output column traversal as one layout decision."""
    selected = set(selected)
    for stage in stages:
        if stage.schedule.matrix_engine == 'sve' and len(stage.outputs) > 1:
            from dataclasses import replace
            from .pointwise_traversal import column_requirements
            if column_requirements(stage.kernel, replace(stage.schedule, output_layout='strided')) is not None:
                group = selected.intersection(stage.outputs)
                if group:
                    yield frozenset(group)
                    selected.difference_update(group)
    yield from (frozenset((node,)) for node in sorted(selected))


def shared_producer_alternatives(plan, kernel, compiler, target, pool, inputs, outputs):
    """Retain the unfused reference and measure bounded joint fusion/layout choices.

    Shared work and lower workspace are not a latency proof: grouping can reduce
    parallel readiness or change downstream code costs. Never replace the default
    plan merely because two expressions have common nodes.
    """
    from dataclasses import replace
    from .auto_schedule import SchedulePlan
    from .composition_layout import _column_export_candidates
    from .composition_resources import joint_preparation_choices
    from .representation_work import select_representation_alternatives
    from .tuning import TuningConfig, _composition_plan, _json

    if pool is None:
        return plan
    report = plan.report
    additions, joint, geometries, identities = [], [], set(), set()
    existing = {_json(row['configuration']) for row in report['candidates']}

    def identity(composition):
        return _json(dict(stages=[dict(kernel=s.kernel.to_dict(include_sources=False),
            schedule=s.schedule.to_dict(), inputs=s.inputs, outputs=s.outputs)
            for s in composition.stages], dependencies=composition.dependencies,
            column_major=composition.column_major, workspace=composition.workspace_bytes))

    def add(choice, composition):
        key = identity(composition)
        if key in identities or _json(choice.to_dict()) in existing:
            return
        identities.add(key)
        estimate = composition.compilation_estimate
        additions.append(dict(configuration=choice.to_dict(), estimate=estimate.to_dict(),
            stages=len(composition.stages),
            status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped'))

    # Compare the established two ordinary matrix geometries, not every tuning
    # combination. Each gets at most one joint column-layout alternative.
    for row in report['candidates']:
        config = TuningConfig.from_dict(row['configuration'])
        part = config.partition
        if (row['status'] not in ('eligible', 'workspace-skipped') or part is None
                or part != replace(part, reuse_preparations=False,
                    column_major=(), _reuse_scratch=False, _serial_stages=False,
                    _bounded_preparation=False, _pack_fanout=False,
                    _shared_demand=False, _shared_producers=False)
                or config.schedule.k_pipeline):
            continue
        geometry = _json(config.schedule.to_dict())
        if geometry in geometries:
            continue
        if len(geometries) == 2:
            break
        geometries.add(geometry)
        choice = replace(config, partition=replace(part, _shared_producers=True))
        try:
            baseline = _composition_plan(config, compiler, kernel, target, pool)
            proposed = _composition_plan(choice, compiler, kernel, target, pool)
        except (ValueError, NotImplementedError):
            continue
        identities.add(identity(baseline))
        if identity(proposed) not in identities:
            variants = [(choice, proposed)]
            add(choice, proposed)
            layouts = _column_export_candidates(proposed, inputs, outputs,
                compiler=compiler, alternatives=True)
            if layouts:
                layout_choice = replace(choice, partition=replace(choice.partition,
                    column_major=layouts[0]))
                try:
                    layout_plan = _composition_plan(layout_choice, compiler, kernel, target, pool)
                except (ValueError, NotImplementedError):
                    pass
                else:
                    add(layout_choice, layout_plan)
                    variants.append((layout_choice, layout_plan))
            resources = []
            for variant, composition in variants:
                resources.extend(joint_preparation_choices(variant, composition, compiler,
                    kernel, target, pool, inputs, outputs, report['workspace_limit']))
            # Share the same resource frontier across layouts, not a Cartesian
            # product of fusion, layout, packing and lifetime switches.
            for resource in select_representation_alternatives(resources, report['workspace_limit']):
                key = _json(resource['configuration'])
                if key in existing:
                    continue
                existing.add(key)
                joint.append(dict(resource, status='eligible' if resource['estimate']['workspace_bytes']
                    <= report['workspace_limit'] else 'workspace-skipped'))
        if len(geometries) == 2:
            break
    if not additions and not joint:
        return plan
    previous = report['candidates']
    position = next((i+1 for i, row in enumerate(previous) if row['status'] == 'eligible'), len(previous))
    report['candidates'] = previous[:position] + additions + joint + previous[position:]
    report['shared_producers'] = dict(version=2, max_candidates=10, candidates=len(additions)+len(joint),
        default='separate-ready-producers', selection='whole-call-correctness-and-measurement',
        layouts='coupled-private-outputs', preparation_placements=dict(version=1,
            max_candidates=6, max_per_geometry=3, candidates=len(joint),
            selection='workspace-production-and-read-capacity-tradeoffs'))
    return SchedulePlan(report)
