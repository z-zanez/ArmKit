"""Static cache budgets for long-reduction, shared packed matrix products."""
from dataclasses import replace


def _task_shape(shape, macro, workers):
    """Bound task specialization while each task retains cache-local traversal."""
    cells = tuple((size + grain - 1) // grain for size, grain in zip(shape, macro))
    budget = 8 * workers
    if cells[0] * cells[1] <= budget:
        return macro
    candidates = []
    for rows in range(1, min(cells[0], budget) + 1):
        columns = min(cells[1], budget // rows)
        groups = ((cells[0] + rows - 1) // rows,
                  (cells[1] + columns - 1) // columns)
        count = ((cells[0] + groups[0] - 1) // groups[0]
                 * ((cells[1] + groups[1] - 1) // groups[1]))
        extents = tuple(group * grain for group, grain in zip(groups, macro))
        candidates.append((-count, extents[0] * extents[1], sum(extents), extents))
    return min(candidates)[-1]


def _resident_int8(schedule, shape, k, lanes, cache_bytes):
    """Keep full-K panels local when a macro tile cannot cover the short axis."""
    grain = 2 * lanes
    # Full-K tasks do not retain a macro-sized partial output. Reserve one
    # quarter for output traffic, and cap dispatch at three worker waves.
    budget = cache_bytes * 3 // 4
    packed_k = (k + 3) // 4 * 4
    axes = []
    for size in shape:
        widths, width = [], grain
        while width <= max(grain, (size + grain - 1) // grain * grain):
            widths.append(width)
            width *= 2
        axes.append(widths)
    choices = []
    for tm in axes[0]:
        for tn in axes[1]:
            rows, cols = (shape[0]+tm-1)//tm, (shape[1]+tn-1)//tn
            count = rows * cols
            if not schedule.threads <= count <= 3 * schedule.threads:
                continue
            packed_outer = sum((min(width,size)+lanes-1)//lanes*lanes
                               for width,size in zip((tm,tn),shape))
            if packed_k * packed_outer > budget:
                continue
            padded = count * min(tm,shape[0]) * min(tn,shape[1])
            choices.append((count, padded, abs(tm-tn), tm, tn))
    if not choices:
        return schedule
    _, _, _, tm, tn = min(choices)
    return replace(schedule, tile=(grain,grain,schedule.tile[2]),
                   task_shape=(tm,tn), packed_layout='tile-interleaved',
                   task_policy='dynamic')


def candidate_schedule(kernel, schedule, target, cache_bytes):
    if (cache_bytes is None or cache_bytes <= 0 or schedule.threads <= 1
            or schedule.matrix_engine != 'sme' or not schedule.shared_packing
            or not target.sme_bits or target.sve_bits != target.sme_bits
            or schedule.math_mode != 'strict' or schedule.cache_block
            or schedule.panel_rows or schedule.panel_columns or schedule.tile_group
            or schedule.direct_rhs or schedule.k_pipeline or schedule.outline_tiles
            or schedule.streaming_packing or schedule.za_export_rows != 1):
        return schedule
    products = [n for n in kernel.nodes
                if n.op in {'matmul', 'batched_matmul', 'block_scaled_matmul'}]
    if len(products) != 1 or products[0].op != 'matmul':
        return schedule
    product = products[0]
    dtype = product.args[0].dtype.value
    if dtype not in {'i8', 'f16', 'bf16'} or (dtype == 'bf16' and schedule.bf16_mode != 'sme-standard'):
        return schedule
    if len(product.shape) != 2 or any(n.shape != product.shape for n in kernel.outputs):
        return schedule
    m, n = product.shape
    k = product.args[0].shape[-1]
    if any(type(size) is not int or size <= 0 for size in (m, n, k)):
        return schedule
    lanes, itemsize = target.sme_bits // 32, 1 if dtype == 'i8' else 2
    budget = cache_bytes // 2
    # A worker revisits many microtiles. Fitting one pair of microtile panels
    # does not imply that its reused operands remain in private L2.
    task = tuple(min(width or size, size)
                 for width, size in zip(schedule.task_shape, (m, n)))
    if len(task) != 2 or itemsize * k * sum(task) <= budget:
        return schedule
    mc = nc = 8 * lanes
    coarse_int8 = dtype == 'i8' and itemsize * k * sum(schedule.tile[:2]) <= budget
    if (coarse_int8 and all(width >= 16 * lanes and width % (16 * lanes) == 0
                              for width in task)):
        # Larger macros reuse packed inputs across more output tiles. Keep
        # one third of private L2 free for code and neighboring streams.
        mc = nc = 16 * lanes
        budget = cache_bytes * 2 // 3
    if m < mc or n < nc:
        if dtype == 'i8':
            return _resident_int8(schedule, (m,n), k, lanes, cache_bytes)
        return schedule
    tasks = ((m + mc - 1) // mc) * ((n + nc - 1) // nc)
    if tasks < schedule.threads or (dtype != 'i8' and tasks * mc * nc * 4 > m * n * 5):
        return schedule
    # Half of private L2 covers both packed panels and the live partial output.
    capacity = (budget - 4 * mc * nc) // (itemsize * (mc + nc))
    if capacity < schedule.tile[2]:
        return schedule
    kc = 1 << (min(k, capacity).bit_length() - 1)
    kc = kc // schedule.tile[2] * schedule.tile[2]
    if kc < schedule.tile[2] or kc >= k:
        return schedule
    if coarse_int8:
        # Four-way byte dot groups need fewer reduction instructions. Retain
        # coarse output ownership and a balanced ZA grid to amortize dispatch.
        task_shape = tuple((size + macro - 1) // macro * macro
                           for size, macro in zip(task, (mc, nc)))
        tile, policy = (2 * lanes, 2 * lanes, schedule.tile[2]), 'static'
        count = ((m + task_shape[0] - 1) // task_shape[0]
                 * ((n + task_shape[1] - 1) // task_shape[1]))
        if count < schedule.threads:
            task_shape = _task_shape((m, n), (mc, nc), schedule.threads)
            tile, policy = (lanes, 4 * lanes, schedule.tile[2]), 'dynamic'
    else:
        task_shape = _task_shape((m, n), (mc, nc), schedule.threads)
        tile, policy = (lanes, 4 * lanes, schedule.tile[2]), 'dynamic'
    if dtype == 'i8':
        # Edge macros execute only existing microtiles. Account for the
        # selected ZA grid, including its masked lanes, rather than a full macro.
        bm, bn = tile[:2]
        padded = ((m+bm-1)//bm*bm) * ((n+bn-1)//bn*bn)
        if padded * 4 > m * n * 5:
            return schedule
    return replace(schedule, tile=tile,
                   cache_block=(mc, nc, kc), packed_layout='tile-interleaved',
                   task_shape=task_shape, task_policy=policy)


def select_schedule(kernel, schedule, *, compiler, target, backend,
                    cache_bytes=None, allow_host_queries=True):
    if schedule.threads <= 1 or schedule.matrix_engine != 'sme' or not schedule.shared_packing:
        return schedule
    from .cache_locality import private_l2_bytes
    if cache_bytes is None and allow_host_queries:
        cache_bytes = private_l2_bytes(target)
    candidate = candidate_schedule(kernel, schedule, target, cache_bytes)
    if candidate == schedule:
        return schedule
    try:
        estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
    except (ValueError, NotImplementedError):
        return schedule
    return candidate if estimate.workspace_bytes <= 1 << 30 else schedule
