"""Offline GEMM launch features derived from the actual compilation paths.

Counts describe logical work and reserved packing capacity, not instruction
counts, memory traffic or predicted time. Runtime stride guards can skip packs.
"""

import json
import math

from .arm import lower_sme, lower_sve
from .partition import partition
from .runtime import workspace_layout
from .schedule import Schedule
from .target import Target


def _matrix(kernel):
    products = [n for n in kernel.nodes if n.op in {'matmul', 'batched_matmul', 'block_scaled_matmul'}]
    if len(products) != 1:
        raise NotImplementedError('GEMM execution profiling requires one matrix product')
    node = products[0]
    m, n = node.shape[-2:]
    k = node.args[0].shape[-1]
    batch = node.shape[:-2]
    return dict(shape=[m, n, k], input_dtype=node.args[0].dtype.value,
                output_dtype=node.dtype.value, operation=node.op,
                logical_operations=2 * math.prod(batch) * m * n * k,
                **(dict(batch_shape=list(batch), batch_count=math.prod(batch)) if batch else {}))


def _streamed_preparation(kernel, schedule, target):
    panel = schedule.panel_rows or schedule.panel_columns
    if not panel or (schedule.direct_rhs and not schedule.panel_rows):
        return {}
    dot = next(n for n in kernel.nodes if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul'))
    m, n = dot.shape[-2:]
    k, lanes = dot.args[0].shape[-1], target.sme_bits // 32
    width = 4 if dot.args[0].dtype.value == 'i8' else 2
    groups = (k + width - 1) // width
    if dot.op == 'block_scaled_matmul':
        bk = dot.attr('block')[2]
        groups = (k + bk - 1) // bk * max(1, (min(k, bk) + 3) // 4)
    extent, other = (m, n) if schedule.panel_rows else (n, m)
    capacity = ((min(extent, panel) + lanes - 1) // lanes) * groups * lanes * 4 if other else 0
    produced = ((extent + lanes - 1) // lanes) * groups * lanes * 4 if other else 0
    batches = math.prod(dot.shape[:-2])
    return dict(streamed_preparation=dict(operand='lhs' if schedule.panel_rows else 'rhs',
                capacity_bytes=capacity if batches else 0, packed_bytes_per_call=produced * batches,
                streaming_regions=batches * ((extent + panel - 1) // panel) if other else 0))


def _batch_preparation(program, target, *, shared_consumer=False):
    regions = []
    for row in (program.workspace_plan or {}).get('batch_preparations', ()):
        if shared_consumer and row['batch_depth'] == 0: continue
        regions.append(dict(kind='batch-setup', batch_depth=row['batch_depth'],
                            capacity_bytes=row['bytes'], executions=row['executions'],
                            byte_budget=row['bytes'] * row['executions']))
    streamed = _streamed_preparation(program.kernel, program.schedule, target).get('streamed_preparation')
    if streamed:
        regions.append(dict(kind='streamed-panel', operand=streamed['operand'],
                            capacity_bytes=streamed['capacity_bytes'],
                            executions=streamed['streaming_regions'], byte_budget=streamed['packed_bytes_per_call']))
    return _preparation_summary(regions)


def _preparation_summary(regions):
    # Byte budgets sum the capacities visited by packing regions, not observed
    # traffic. Runtime guards and producer sharding can perform less work.
    return dict(preparation_regions=regions,
                preparation_capacity_bytes=sum(r['capacity_bytes'] for r in regions),
                preparation_executions=sum(r['executions'] for r in regions),
                preparation_byte_budget=sum(r['byte_budget'] for r in regions))


def inspect_gemm_execution(compiler, kernel, *, backend, schedule, target, include_sources=True):
    """Describe fused/private/shared launches without invoking a compiler.

    An explicit target is required: host discovery must not turn an offline
    analysis into a description of the analyst's machine. Source hashes use
    exactly the source generation paths used by Compiler.build. Disabling
    include_sources retains lowering checks and resource analysis but does not
    claim emitter acceptance or source identity.
    """
    if not isinstance(schedule, Schedule) or not isinstance(target, Target):
        raise TypeError('execution profiling requires Schedule and explicit Target')
    if backend not in ('c', 'llvm'):
        raise ValueError('backend must be c or llvm')
    if schedule.matrix_engine not in ('sme', 'sve'):
        raise NotImplementedError('GEMM execution profiling requires an Arm matrix/vector schedule')
    if type(include_sources) is not bool:
        raise TypeError('include_sources must be a boolean')
    compiler._validate_arm_toolchain()
    matrix = _matrix(kernel)
    batched = matrix['operation'] == 'batched_matmul'
    lowerer = lower_sme if schedule.matrix_engine == 'sme' else lower_sve
    groups, sizes, batch_cache = [], [], {}
    if schedule.shared_packing:
        from .shared_launch import lower_shared, stage_source
        stages = lower_shared(kernel, schedule, target)
        plan = stages.plan.to_dict()
        capacities = {(g['producer']['task'], g['producer']['region']): g['size']
                      for g in plan['preparations']}
        for role, specs in (('prepare', stages.producers), ('compute', stages.consumers)):
            tasks = []
            for index, stage in enumerate(specs):
                source_hash = None
                if include_sources:
                    _, _, metadata = stage_source(compiler, stage, stages.plan, backend)
                    source_hash = metadata['source_sha256']
                local = [g for g in plan.get('local_preparations', ())
                         if role == 'compute' and g['producer']['task'] == stage.task]
                pack = (capacities[(stage.task, stage.region)] if role == 'prepare'
                        else sum(g['size'] for g in local))
                streamed = _streamed_preparation(stage.program.kernel, stage.program.schedule, target) if role == 'compute' else {}
                pack += streamed.get('streamed_preparation', {}).get('capacity_bytes', 0)
                work = 0 if role == 'prepare' else _matrix(stage.program.kernel)['logical_operations']
                task = dict(source_sha256=source_hash,
                            logical_operations=work, preparation_capacity_bytes=pack, **streamed)
                if batched:
                    if role == 'prepare':
                        task.update(_preparation_summary([dict(kind='shared-setup', capacity_bytes=pack,
                            executions=1, byte_budget=pack, shard=stage.shard, shards=stage.shards)]))
                    else:
                        key = (stage.program.kernel.digest, stage.program.schedule)
                        if key not in batch_cache:
                            original = lowerer(stage.program.kernel, stage.program.schedule, target)
                            batch_cache[key] = _batch_preparation(original, target, shared_consumer=True)
                        regions = [*batch_cache[key]['preparation_regions'], *(
                            dict(kind='local-setup', capacity_bytes=g['size'], executions=1,
                                 byte_budget=g['size']) for g in local)]
                        task.update(_preparation_summary(regions))
                tasks.append(task)
            groups.append(dict(role=role, tasks=tasks))
        workspace = plan['workspace_bytes']
        deduplicated = plan['deduplicated_storage_bytes']
    else:
        kernels = (kernel,) if schedule.threads == 1 else tuple(t.kernel for t in partition(kernel, schedule).tasks)
        child = schedule if schedule.threads == 1 else schedule.child_schedule()
        cache, tasks = {}, []
        for task in kernels:
            if task.digest not in cache:
                metadata = None
                if include_sources:
                    _, _, metadata = compiler._source(task, backend, child, target)
                program = lowerer(task, child, target)
                cache[task.digest] = (metadata['source_sha256'] if metadata else None,
                                     program.workspace_bytes, sum(r.size for r in program.preparations))
                if batched: batch_cache[task.digest] = _batch_preparation(program, target)
            source_hash, workspace_bytes, capacity = cache[task.digest]
            streamed = _streamed_preparation(task, child, target)
            capacity += streamed.get('streamed_preparation', {}).get('capacity_bytes', 0)
            sizes.append(workspace_bytes)
            tasks.append(dict(source_sha256=source_hash,
                              logical_operations=_matrix(task)['logical_operations'],
                              preparation_capacity_bytes=capacity, **streamed))
            if batched: tasks[-1].update(batch_cache[task.digest])
        groups.append(dict(role='fused', tasks=tasks))
        workspace = sizes[0] if schedule.threads == 1 else workspace_layout(sizes)[1]
        deduplicated = 0
    tasks = [task for group in groups for task in group['tasks']]
    logical_operations = sum(task['logical_operations'] for task in tasks)
    if logical_operations != matrix['logical_operations']:
        raise ValueError('partitioned logical matrix work disagrees with the original GEMM')
    policy = 'serial' if schedule.threads == 1 else schedule.task_policy
    workers = 1 if policy in ('serial', 'caller') else schedule.threads
    # This idealized bound ignores packing, epilogues, imbalance and dispatch.
    # It is a model feature, never a throughput or speedup assertion.
    ideal_work = sum(max(max((t['logical_operations'] for t in group['tasks']), default=0),
                         (sum(t['logical_operations'] for t in group['tasks']) + workers - 1) // workers)
                     for group in groups)
    return dict(version=2 if batched else 1, kind='gemm-execution-profile', kernel_digest=kernel.digest,
                backend=backend, target=target.to_dict(),
                toolchain=json.loads(json.dumps(compiler.identity)), schedule=schedule.to_dict(),
                matrix=matrix, groups=groups, policy=policy, workers=workers,
                worker_stages=0 if policy in ('serial', 'caller') else len(groups),
                workspace_bytes=workspace, task_count=len(tasks),
                unique_sources=len({t['source_sha256'] for t in tasks}) if include_sources else None,
                preparation_capacity_bytes=sum(t['preparation_capacity_bytes'] for t in tasks),
                deduplicated_storage_bytes=deduplicated,
                ideal_matrix_operations_per_worker=ideal_work,
                measured=False,
                **(dict(preparation_executions=sum(t['preparation_executions'] for t in tasks),
                        preparation_byte_budget=sum(t['preparation_byte_budget'] for t in tasks),
                        preparation_budget_is_upper_bound=True, physical_memory_traffic=False) if batched else {}),
                **({} if include_sources else {'source_identity': 'omitted', 'emitter_checked': False}))
