"""Source planning shared by interactive, offline and inspection entry points."""
from dataclasses import replace

from .block_policy import DEFAULT_POLICY, apply


def plan_source(kernel, compiler, target, backend, schedule, *, workers=1, task_grid=False,
                allow_host_queries=True, policy=None, column_exports=False, resources=None,
                pool_context=None):
    if resources is not None:
        if resources.target != target:
            raise ValueError('planning target differs from execution resources')
        allow_host_queries = False
    cache_bytes = None if resources is None else resources.cache_bytes
    if type(workers) is not int or workers < 1:
        raise ValueError('worker budget must be a positive integer')
    automatic = schedule is None
    composition = None
    if schedule is None:
        if policy == DEFAULT_POLICY:
            policy = None
        if not task_grid and policy is None:
            from .contraction_panels import panel_schedule, whole_panel_alternative
            panels = panel_schedule(kernel, target, workers)
            if panels is None and workers > 1 and any(n.op == 'matmul' and n.args[0].dtype.value
                                                      in ('f16', 'i8') for n in kernel.nodes):
                from .contraction_panels import check_serial_alternative, packed_panel_schedule
                from .performance_profile import for_resources
                context = resources
                if context is None and pool_context is not None and allow_host_queries:
                    from .logical_tiles import planning_resources
                    context = planning_resources(pool_context, workers=workers)
                if context is not None:
                    profile = for_resources(context, backend, compiler, include_panel_only=True)
                    panels = packed_panel_schedule(kernel, target, workers, profile)
                    if panels is not None and check_serial_alternative(kernel, panels, workers):
                        from .composition import plan_composition
                        from .composition_storage import default_scratch
                        try:
                            staged = plan_composition(kernel, compiler=compiler, target=target,
                                                      backend=backend, workers=workers)
                        except (ValueError, NotImplementedError):
                            staged = None
                        if (staged is not None and len(staged.stages) > 1
                                and all(s.schedule.threads == 1 for s in staged.stages)):
                            staged = default_scratch(staged)
                            if staged.workspace_bytes <= 1 << 30:
                                return None, staged
            if panels is not None:
                panels = apply(panels, DEFAULT_POLICY, automatic=True)
                admitted = []
                for candidate in (panels, whole_panel_alternative(kernel, panels)):
                    if candidate is None:
                        continue
                    try:
                        estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
                    except (ValueError, NotImplementedError):
                        continue
                    limit = min(1 << 30, candidate.threads * cache_bytes) if cache_bytes else 1 << 30
                    if estimate.workspace_bytes <= limit:
                        admitted.append((estimate.workspace_bytes, candidate))
                if admitted:
                    incumbent = min(admitted, key=lambda item: item[0])[1]
                    if len(admitted) > 1 and resources is not None:
                        from .performance_profile import for_resources
                        from .contraction_panels import rank_panel_times
                        profile = for_resources(resources, backend, compiler, include_panel_only=True)
                        if profile is not None:
                            incumbent = rank_panel_times(kernel, admitted, incumbent, profile)
                    return incumbent, None
        from .auto_schedule import _default_schedule
        schedule = _default_schedule(kernel, compiler=compiler, target=target, backend=backend,
                                     allow_host_queries=allow_host_queries, column_exports=column_exports,
                                     workers=1 if task_grid else workers)
        from .sve_matmul import expanded_row_axis
        products = [n for n in kernel.nodes if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
        fused_rows = (not task_grid and workers == 1 and schedule is not None and schedule.matrix_engine == 'sve'
                      and all(expanded_row_axis(n) is not None and n.args[0] not in kernel.outputs
                              and sum(p.args.count(n.args[0]) for p in kernel.nodes) == 1 for n in products))
        if (not fused_rows and not task_grid and workers == 1 and len(products) == 1
                and schedule is not None and schedule.matrix_engine == 'sve'):
            from .sve_matvec import permuted_schedule
            fused_rows = schedule == permuted_schedule(kernel, target, schedule.output_layout)
        if products and (schedule is None or schedule.matrix_engine != 'sme') and not fused_rows:
            from .composition import plan_composition
            try:
                candidate = plan_composition(kernel, compiler=compiler, target=target,
                                             backend=backend, workers=1 if task_grid else workers)
            except (ValueError, NotImplementedError):
                pass
            else:
                if not task_grid:
                    from .composition_storage import default_scratch
                    candidate = default_scratch(candidate, cache_bytes=cache_bytes,
                                                allow_host_queries=allow_host_queries)
                if len(candidate.stages) > 1 and candidate.workspace_bytes <= 1 << 30:
                    composition = candidate
        if schedule is None and composition is None:
            raise NotImplementedError('no legal native JIT schedule for this expression')
        if composition is None and not task_grid and workers > 1:
            from .parallel_reduction import default_reduction_plan
            composition = default_reduction_plan(kernel, schedule, compiler=compiler,
                target=target, backend=backend, workers=workers)
        if composition is None and not task_grid and workers > 1:
            from .auto_schedule import _default_parallel_schedule
            schedule = _default_parallel_schedule(kernel, schedule, compiler=compiler,
                target=target, backend=backend, workers=workers,
                allow_host_queries=allow_host_queries, cache_bytes=cache_bytes)
        if composition is None and not task_grid:
            from .auto_schedule import _default_serial_preparation
            schedule = _default_serial_preparation(kernel, schedule, compiler=compiler,
                target=target, backend=backend, allow_host_queries=allow_host_queries,
                cache_bytes=cache_bytes, serial_grid=True,
                allow_panels=policy is None or policy.reuse != 'none')
    if schedule is not None and schedule.matrix_engine in {'sme', 'sve'} and (automatic or policy is not None):
        schedule = apply(schedule, policy or DEFAULT_POLICY, automatic=automatic)
    if composition is not None and policy is not None:
        stages = tuple(replace(stage, schedule=apply(stage.schedule, policy))
                       for stage in composition.stages)
        updated = replace(composition, stages=stages)
        estimate = compiler.inspect_group(updated.group, schedules=tuple(s.schedule for s in stages),
            backend=backend, target=target, workers=composition.estimate.workers)
        composition = replace(updated, estimate=estimate)
    return schedule, composition


def describe_execution(compiler, kernel, schedule, target, backend, *, register_lifetimes=False):
    """Describe actual child programs; never lower a parallel schedule as one tile."""
    from .block_planner import plan
    from .block_policy import DEFAULT_POLICY
    if schedule.threads == 1:
        _, _, metadata = compiler._source(kernel, backend, schedule, target)
        block = metadata.get('block_plan')
        if block is None:
            block = plan(kernel, schedule, target, schedule._block_policy or DEFAULT_POLICY,
                         orient=False).to_dict()
        result = dict(block, schedule=metadata['schedule'], source_sha256=metadata['source_sha256'],
                      workspace_bytes=metadata['workspace_bytes'])
        if register_lifetimes:
            result['register_pressure'] = _register_lifetimes(compiler, kernel, schedule, target, backend)
        return result
    from .partition import partition
    from .runtime import workspace_layout
    tasks = partition(kernel, schedule)
    report = dict(kind='parallel', schedule=schedule.to_dict(), workers=schedule.threads,
                  partition=tasks.to_dict())
    if schedule.shared_packing:
        from .shared_launch import shared_source_records
        stages, records = shared_source_records(compiler, kernel, backend, schedule, target)
        report.update(shared_preparation=stages.plan.to_dict(),
            workspace_bytes=stages.plan.to_dict()['workspace_bytes'],
            stages=[dict(role=stage.role, task=stage.task, region=stage.region,
                         schedule=stage.program.schedule.to_dict(),
                         source_sha256=record[2]['source_sha256'],
                         workspace_bytes=stage.program.workspace_bytes,
                         origin_block_plan=stage.program.block_plan)
                    for stage, record in zip(stages.producers + stages.consumers, records)])
        if register_lifetimes:
            from .emission_pressure import program_pressure
            from .lowered_work import _emission_program
            for row, stage in zip(report['stages'], stages.producers + stages.consumers):
                row['register_pressure'] = program_pressure(
                    _emission_program(stage.program, backend, role=stage.role), explain=True)
        return report
    serial = schedule.child_schedule()
    children, sizes = {}, []
    for task in tasks.tasks:
        if task.kernel.digest not in children:
            _, _, metadata = compiler._source(task.kernel, backend, serial, target)
            children[task.kernel.digest] = dict(schedule=metadata['schedule'],
                source_sha256=metadata['source_sha256'], workspace_bytes=metadata['workspace_bytes'],
                block_plan=metadata.get('block_plan'))
            if register_lifetimes:
                children[task.kernel.digest]['register_pressure'] = _register_lifetimes(
                    compiler, task.kernel, serial, target, backend)
        sizes.append(children[task.kernel.digest]['workspace_bytes'])
    offsets, size = workspace_layout(sizes)
    report.update(children=children, workspace_offsets=list(offsets), workspace_bytes=size)
    return report


def _register_lifetimes(compiler, kernel, schedule, target, backend):
    from .emission_pressure import program_pressure
    if schedule.matrix_engine in {'sve', 'sme'}:
        from .compilation_reuse import arm_emission_program
        program = arm_emission_program(compiler, kernel, backend, schedule, target)
    else:
        from .lowering import lower
        program = lower(kernel, schedule)
    return program_pressure(program, explain=True)


def describe_composition(compiler, composition, *, register_lifetimes=False):
    from .composition_storage import stage_dependencies
    intermediate_offsets, intermediate_bytes = composition.intermediate_layout
    scratch_offsets, scratch_bytes = composition.scratch_layout
    dependencies = stage_dependencies(composition)
    return dict(kind='composition', workers=composition.estimate.workers,
        workspace_bytes=composition.workspace_bytes,
        dependencies=[[edge.source, edge.target] for edge in dependencies.edges],
        dependency_stages=[list(stage) for stage in dependencies.stages],
        stage_bindings=[dict(inputs=[list(pair) for pair in stage.inputs], outputs=list(stage.outputs))
                        for stage in composition.stages],
        intermediates=[dict(value=value, offset=offset)
                       for value, offset in zip(composition.intermediate_ids, intermediate_offsets)],
        intermediate_bytes=intermediate_bytes, scratch_offsets=list(scratch_offsets), scratch_bytes=scratch_bytes,
        stages=[describe_execution(compiler, stage.kernel, stage.schedule, composition.target,
                                   composition.backend, register_lifetimes=register_lifetimes)
                for stage in composition.stages])
