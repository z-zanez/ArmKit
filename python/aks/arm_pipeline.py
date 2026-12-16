"""Arm block planning and instruction lowering, independent of cache lifetime."""
from dataclasses import replace


def planned_arm_program(kernel, backend, schedule, target):
    requested = schedule
    schedule, block_plan, automatic = plan_arm_request(kernel, schedule, target)
    def build():
        result = _lower_arm(block_plan.kernel, backend, schedule, target, block_plan, automatic)
        return describe_block_program(result, requested, block_plan, automatic)
    program = build()
    if automatic:
        from .resident_streams import lower as resident_streams
        program = resident_streams(program, target, build)
        def resident_build():
            return resident_streams(build(), target, build)
        from .uniform_streams import lower as uniform_streams
        program = uniform_streams(program, target, resident_build)
    return program


def describe_block_program(program, requested, block_plan, automatic):
    from .uniform_predicates import lower
    from .loop_predicates import lower as lower_loop_predicates
    program = lower_loop_predicates(lower(program))
    return replace(program, schedule=replace(program.schedule, _block_policy=requested._block_policy,
        _block_automatic=requested._block_automatic), block_plan={
        **block_plan.to_dict(), 'automatic': automatic,
        'lowered_regions': program.block_plan or {},
        'workspace_bytes': program.workspace_bytes})


def plan_arm_request(kernel, schedule, target):
    from .bounded_selects import simplify
    from .loop_peeling import peel
    from .block_planner import plan
    from .block_policy import DEFAULT_POLICY
    from .region_sme import has_region_products
    automatic = schedule._block_automatic
    policy = schedule._block_policy or DEFAULT_POLICY
    schedule = replace(schedule, _block_policy=None, _block_automatic=False)
    structured = schedule.matrix_engine == 'sme' and has_region_products(kernel)
    if automatic and structured:
        schedule = replace(schedule, workspace_reuse=True, state_rotation=True,
                           k_pipeline=False, reduction_unroll=1, load_ahead=0)
    elif schedule.k_pipeline and policy.pipeline != 'auto':
        depth = policy.pipeline
        schedule = replace(schedule, k_pipeline=depth > 1,
                           load_ahead=min(schedule.load_ahead, depth - 1) if depth > 1 else 0,
                           reduction_unroll=schedule.reduction_unroll if depth > 1 else 1)
    kernel = simplify(peel(kernel))
    block_plan = plan(kernel, schedule, target, policy,
                      orient=structured, automatic=automatic and structured)
    return schedule, block_plan, automatic


def _lower_arm(kernel, backend, schedule, target, block_plan, automatic):
    from .arm import lower_sme, lower_sve
    if schedule.matrix_engine not in ('sme', 'sve'):
        raise ValueError('Arm pipeline requires an SME or SVE schedule')
    from .sme_fp64_direct import eligible, DirectFP64SMELowerer
    if eligible(kernel, schedule, target):
        return DirectFP64SMELowerer(kernel, schedule, target).lower()
    from . import sve_operand_pipeline
    if block_plan.policy.pipeline != 1 and sve_operand_pipeline.eligible(kernel, backend, schedule):
        return sve_operand_pipeline.lower(kernel, schedule, target, block_plan=block_plan)
    program = (lower_sme(kernel, schedule, target, block_plan=block_plan, automatic=automatic)
               if schedule.matrix_engine == 'sme' else lower_sve(kernel, schedule, target, block_plan=block_plan))
    from . import sve_reduction_pair
    return (sve_reduction_pair.lower(program, kernel, schedule, target, block_plan=block_plan)
            if sve_reduction_pair.eligible(kernel, backend, schedule) else program)


def shared_task_program(kernel, schedule, target, segment_cache=None):
    """Plan before extracting shared packing; keep its stage IR backend-neutral."""
    from .arm import lower_sme, lower_sve
    from .fp64_segmented import lower_shared_task
    requested = schedule
    schedule, block_plan, automatic = plan_arm_request(kernel, schedule, target)
    kernel = block_plan.kernel
    program = lower_shared_task(kernel, schedule, target, segment_cache)
    if program is None:
        # Explicit schedules retain the established instruction order. Policies
        # opt into block lifetimes before preparation extraction consumes the IR.
        options = dict(block_plan=block_plan) if requested._block_policy is not None else {}
        if schedule.matrix_engine == 'sme':
            if options:
                options['automatic'] = automatic
            program = lower_sme(kernel, schedule, target, **options)
        else:
            program = lower_sve(kernel, schedule, target, **options)
    return describe_block_program(program, requested, block_plan, automatic)
