"""SME lowering work and task-placement diagnostics, not hardware counters."""

from .execution_profile import _matrix, inspect_gemm_execution
from .partition import partition


_SME_FIELDS = ('sme_outer_products', 'za_row_exports', 'za_zeroes',
               'partial_sum_bytes', 'output_vector_stores')
_FIELDS = ('task_count', 'logical_operations', 'preparation_capacity_bytes', *_SME_FIELDS)
_BATCH_FIELDS = (*_FIELDS, 'preparation_executions', 'preparation_byte_budget')


def _compute_work(kernel, schedule, target):
    matrix = _matrix(kernel)
    m, n, k = matrix['shape']
    batch_count = matrix.get('batch_count', 1)
    if schedule.matrix_engine != 'sme':
        return {name: None for name in _SME_FIELDS}
    if not m or not n or not batch_count:
        return dict.fromkeys(_SME_FIELDS, 0)
    lanes = target.sme_bits // 32
    rows, columns = (m + lanes - 1) // lanes, (n + lanes - 1) // lanes
    if schedule._hybrid_fp32:
        full_rows = m // lanes
        tile_columns = min(4 // full_rows, columns)
        groups = (columns + tile_columns - 1) // tile_columns
        return dict(sme_outer_products=full_rows * tile_columns * groups * k,
                    za_row_exports=full_rows * lanes * columns, za_zeroes=groups,
                    partial_sum_bytes=0, output_vector_stores=m * columns)
    bm, bn, _ = schedule.tile
    output_tiles = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    row_vectors = m * columns
    dtype = matrix['input_dtype']
    width = {'f32': 1, 'i8': 4, 'f16': 2, 'bf16': 2}[dtype]
    terms = (k + width - 1) // width
    exports, zeroes, partial = row_vectors, output_tiles, 0
    if matrix['operation'] == 'block_scaled_matmul':
        dot = next(node for node in kernel.nodes if node.op == 'block_scaled_matmul')
        block_k = dot.attr('block')[2]
        groups = (k + block_k - 1) // block_k
        from .scale_words import packed_words
        terms = packed_words(k, block_k)
        batches = (groups + (1 if schedule.pair_scale_groups else 0)) // (2 if schedule.pair_scale_groups else 1)
        exports = row_vectors * groups
        zeroes = output_tiles * batches
        # Initialize and finish once, then read/write once per group (or pair).
        partial = m * n * 4 * (2 + 2 * batches)
    if schedule.cache_block:
        panels = max(1, (k + schedule.cache_block[2] - 1) // schedule.cache_block[2])
        exports = row_vectors * panels
        zeroes = output_tiles * panels
        partial = m * n * 4 * 2 * (panels - 1)
    matrix_tiles = output_tiles * (bm // lanes) * (bn // lanes) if (
        bm != lanes or schedule.load_ahead or schedule.cache_block or schedule.direct_rhs
        or schedule.k_pipeline) else rows * columns
    result = dict(sme_outer_products=matrix_tiles * terms, za_row_exports=exports,
                  za_zeroes=zeroes, partial_sum_bytes=partial, output_vector_stores=row_vectors)
    if dtype == 'f64':
        # The FP64 lowerer emits only nonempty outer products on peeled edges.
        result['sme_outer_products'] = rows * columns * terms
        if schedule.output_layout == 'strided':
            result['output_vector_stores'] = None
    if (schedule.output_layout == 'strided' and matrix['operation'] == 'matmul' and dtype == 'f32'
            and bm == lanes and schedule.reduction_unroll == 1 and not schedule.k_pipeline
            and len(kernel.outputs) == 1):
        from .sme_column_output import column_epilogue_views
        dot = next(node for node in kernel.nodes if node.op == 'matmul')
        # Output strides are not supplied to this static inspector. Runtime
        # may export columns rather than rows, with a different vector count.
        if column_epilogue_views(kernel.outputs[0], dot) is not None:
            result['za_row_exports'] = result['output_vector_stores'] = None
    return {name: None if value is None else value * batch_count for name, value in result.items()}


def _sum(tasks, fields=_FIELDS):
    return {name: (None if any(task[name] is None for task in tasks) else sum(task[name] for task in tasks))
            for name in fields}


def _loads(tasks, workers, policy, fields=_FIELDS):
    total = _sum(tasks, fields)
    if policy == 'dynamic':
        lower = {name: None if total[name] is None else
                 max(max((task[name] for task in tasks), default=0), (total[name] + workers - 1) // workers)
                 for name in fields}
        return dict(assignment='runtime-dynamic', workers=None, lower_bound=lower, upper_bound=total)
    # Match the native pool's contiguous quotient/remainder partition, not
    # round-robin assignment or ideal averaging of unequal boundary tasks.
    per, extra = divmod(len(tasks), workers)
    records = []
    for worker in range(workers):
        start = per * worker + min(worker, extra)
        stop = start + per + (worker < extra)
        records.append(dict(worker=worker, task_indices=list(range(start, stop)), totals=_sum(tasks[start:stop], fields)))
    maximum = {name: None if total[name] is None else max(row['totals'][name] for row in records)
               for name in fields}
    return dict(assignment='serial' if policy in ('serial', 'caller') else 'static-contiguous',
                workers=records, lower_bound=maximum, upper_bound=maximum)


def inspect_gemm_work(compiler, kernel, *, backend, schedule, target, include_sources=True):
    """Expose padded SME work and real static assignments alongside execution.

    Counts describe the current shared lowering's operations, not optimized
    machine instructions, measured traffic or time. Dynamic worker assignment
    is unknown; expose bounds rather than pretending to know its execution.
    """
    execution = inspect_gemm_execution(compiler, kernel, backend=backend, schedule=schedule,
                                       target=target, include_sources=include_sources)
    batched = execution['version'] == 2
    fields = _BATCH_FIELDS if batched else _FIELDS
    if schedule.shared_packing:
        from .shared_launch import lower_shared
        stages = lower_shared(kernel, schedule, target)
        kernels = [None] * len(stages.producers) + [stage.program.kernel for stage in stages.consumers]
    else:
        kernels = [kernel] if schedule.threads == 1 else [task.kernel for task in partition(kernel, schedule).tasks]
    child = schedule if schedule.threads == 1 else schedule.child_schedule()
    groups, index, cache = [], 0, {}
    for group in execution['groups']:
        tasks = []
        for original in group['tasks']:
            task_kernel = kernels[index]
            index += 1
            if task_kernel is None:
                values = dict.fromkeys(_SME_FIELDS, 0)
                shape = None
            else:
                if task_kernel.digest not in cache:
                    cache[task_kernel.digest] = _compute_work(task_kernel, child, target)
                values = cache[task_kernel.digest]
                shape = _matrix(task_kernel)['shape']
            tasks.append(dict(task_count=1, matrix_shape=shape,
                              logical_operations=original['logical_operations'],
                              preparation_capacity_bytes=original['preparation_capacity_bytes'], **values))
            if batched:
                matrix = _matrix(task_kernel) if task_kernel is not None else None
                tasks[-1].update(batch_shape=matrix['batch_shape'] if matrix else None,
                    batch_count=matrix['batch_count'] if matrix else 0,
                    **{name: original[name] for name in ('preparation_executions', 'preparation_byte_budget')})
        groups.append(dict(role=group['role'], tasks=tasks, totals=_sum(tasks, fields),
                           load=_loads(tasks, execution['workers'], execution['policy'], fields)))
    if index != len(kernels): raise ValueError('work profile task mapping differs from execution profile')
    return dict(version=2 if batched else 1, kind='gemm-lowering-work', execution=execution, groups=groups,
                measured=False, machine_instruction_counts=False, physical_memory_traffic=False,
                numerical_compilation=False, defaults_changed=False)
