"""Metadata-only ordered-FMA defaults; explicit strict SVE stays available."""
from dataclasses import replace

from .schedule import Schedule


def serial_schedule(kernel, target):
    schedule = _serial_schedule(kernel, target, singleton_output=True)
    return select_narrow_output(kernel, schedule, target)


def select_narrow_output(kernel, schedule, target):
    if (schedule is None or schedule.matrix_engine != 'sme' or schedule.threads != 1
            or schedule.tile_group or schedule.shared_packing or schedule.direct_rhs
            or 'sme-fa64' not in target.features):
        return schedule
    m, n = kernel.outputs[0].shape
    k = kernel.outputs[0].args[0].shape[1]
    if min(m, n, k) <= 0:
        return schedule
    lanes = target.sme_bits // 64
    rows, columns = (m + lanes - 1) // lanes, (n + lanes - 1) // lanes
    if rows * columns > 8:
        rm, cn = schedule.tile[0] // lanes, schedule.tile[1] // lanes
        if columns < cn and rows > rm:
            rm, cn = min(rows, 8 // columns), columns
        elif rows < rm and columns > cn:
            rm, cn = rows, min(columns, 8 // rows)
        schedule = replace(schedule, tile=(rm * lanes, cn * lanes, schedule.tile[2]))
    from .sme_fp64_direct import eligible

    bm, bn, bk = schedule.tile
    # Keep whole-output residency, but bound gathered rows on multiple passes.
    if m > bm and bm > 2 * lanes and eligible(kernel, schedule, target):
        return replace(schedule, tile=(2 * lanes, bn, bk))
    return schedule


def _serial_schedule(kernel, target, *, singleton_output):
    required = {'sme', 'sve', 'sve2', 'sme-f64f64'}
    if (not required <= set(target.features) or not target.sme_bits or not target.sve_bits
            or not kernel.is_concrete or len(kernel.outputs) != 1
            or kernel.outputs[0].op != 'matmul'
            or sum(node.op == 'matmul' for node in kernel.nodes) != 1
            or any(node.dtype.value != 'f64'
                   or node.op not in {'input', 'index', 'transpose', 'matmul'}
                   for node in kernel.nodes)):
        return None
    lanes = target.sme_bits // 64
    schedule = Schedule(matrix_engine='sme', tile=(2 * lanes, 4 * lanes, 32))
    from .cache_locality import private_l2_bytes

    dot = kernel.outputs[0]
    shape = (*dot.shape, dot.args[0].shape[1])
    vector_lanes = target.sve_bits // 64
    if all(0 < extent <= 2 * vector_lanes for extent in shape):
        # Eight rows of two column vectors fit the sixteen-accumulator budget.
        rows = 8 if shape[0] > 4 else 4
        return Schedule(matrix_engine='sve', tile=(rows, 2 * vector_lanes, 1), math_mode='fast')
    if singleton_output and min(dot.shape) == 1:
        return Schedule(matrix_engine='sve', tile=(1, 4 * vector_lanes, 1), math_mode='fast')
    cache = private_l2_bytes(target)
    schedule = select_serial_traversal(schedule, shape, cache)
    schedule = select_output_group(schedule, shape, cache)
    return select_output_fit(kernel, schedule, target)


def select_output_fit(kernel, schedule, target):
    from .sme_fp64_direct import _eligible

    # Packing admission must not alter the separately selected ZA geometry.
    if not _eligible(kernel, schedule, target, single_pass=False):
        return schedule
    lanes = target.sme_bits // 64
    rows, columns = ((size + lanes - 1) // lanes for size in kernel.outputs[0].shape)
    if rows * columns > 8:
        return schedule
    # Keep a register-resident output in one pass without reserving absent tiles.
    return replace(schedule, tile=(rows * lanes, columns * lanes, schedule.tile[2]))


def working_bytes(k, rows, columns):
    return 8 * (k * columns + rows * k + rows * columns)


def select_serial_traversal(schedule, shape, cache_bytes):
    if (len(shape) != 3 or min(shape) <= 0 or not cache_bytes or cache_bytes <= 0
            or schedule != Schedule(matrix_engine='sme', tile=schedule.tile)):
        return schedule
    m, n, k = shape
    bm, bn, _ = schedule.tile
    if m <= bm or n <= bn:
        return schedule
    row_working = 8 * (k * n + bm * k + bm * bn)
    if row_working > cache_bytes and working_bytes(k, bm, bn) <= cache_bytes * 3 // 4:
        return replace(schedule, tile_order='column-major')
    return schedule


def select_output_group(schedule, shape, cache_bytes):
    if (len(shape) != 3 or min(shape) <= 0 or not cache_bytes or cache_bytes <= 0
            or schedule != Schedule(matrix_engine='sme', tile=schedule.tile,
                                    tile_order=schedule.tile_order)):
        return schedule
    m, n, k = shape
    # Retain whole-width reuse when B leaves a quarter of L2 for other traffic.
    if 8 * k * n <= cache_bytes * 3 // 4:
        return schedule
    bm, bn, _ = schedule.tile
    counts = ((m + bm - 1) // bm, (n + bn - 1) // bn)

    def powers(count):
        value = 2
        while value <= count:
            yield value
            value *= 2

    choices = [(gm, gn) for gm in powers(counts[0]) for gn in powers(counts[1])
               if working_bytes(k, bm * gm, bn * gn) <= cache_bytes // 2]
    group = max(choices, key=lambda g: (g[0] * g[1], -abs(bm * g[0] - bn * g[1])),
                default=())
    from .fp64_groups import refine_output_group
    previous = replace(schedule, tile_group=group) if group else schedule
    return refine_output_group(previous, shape, cache_bytes)


def select_grid(schedule, shape, cache_bytes):
    if (len(shape) != 3 or min(shape) <= 0 or not cache_bytes or cache_bytes <= 0
            or schedule.matrix_engine != 'sme' or not schedule.shared_packing
            or schedule.threads < 4 or schedule.task_policy != 'static'
            or schedule.task_shape or schedule.task_rows or schedule.task_axis != 0
            or schedule.tile_order != 'row-major'):
        return schedule
    m, n, k = shape
    bm, bn, _ = schedule.tile
    workers = schedule.threads
    if ((m + bm - 1) // bm) * ((n + bn - 1) // bn) < 4 * workers:
        return schedule
    choices = []
    for row_groups in range(2, workers):
        if workers % row_groups:
            continue
        col_groups = workers // row_groups
        if col_groups < 2:
            continue
        rows = (m + row_groups * bm - 1) // (row_groups * bm) * bm
        cols = (n + col_groups * bn - 1) // (col_groups * bn) * bn
        nr, nc = (m + rows - 1) // rows, (n + cols - 1) // cols
        tasks = nr * nc
        if nr < 2 or nc < 2 or tasks > workers or tasks * 4 < workers * 3:
            continue
        traffic = 8 * k * (m * nc + n * nr)
        overflow = max(0, working_bytes(k, bm, cols) - cache_bytes * 3 // 4)
        choices.append((overflow, traffic, -tasks, rows * cols, rows, cols))
    if not choices:
        return schedule
    *_, rows, cols = min(choices)
    selected = replace(schedule, task_shape=(rows, cols), task_rows=0)
    if working_bytes(k, bm, cols) <= cache_bytes:
        return selected
    columns = (n + workers * bn - 1) // (workers * bn) * bn
    tasks = (n + columns - 1) // columns
    if (tasks * 4 >= workers * 3 and tasks <= workers
            and working_bytes(k, bm, columns) <= cache_bytes):
        return replace(schedule, task_axis=1)
    return selected


def task_working_bytes(shape, schedule):
    m, n, k = shape
    rows, cols = (min(size, width) for size, width in zip((m, n), schedule.task_shape))
    bm, bn, _ = schedule.tile
    padded_rows = (rows + bm - 1) // bm * bm
    padded_cols = (cols + bn - 1) // bn * bn
    # Charge source panels and packed panels, including reserved RHS fallback.
    return 8 * (k * (rows + cols + padded_rows + padded_cols) + rows * cols)


def select_local_preparation(schedule, shape, cache_bytes):
    if (len(shape) != 3 or min(shape) <= 0 or not cache_bytes or cache_bytes <= 0
            or schedule.matrix_engine != 'sme' or schedule.threads < 4
            or not schedule.shared_packing or not schedule.direct_rhs
            or schedule.task_policy != 'static' or schedule.task_rows or schedule.task_axis != 0
            or len(schedule.task_shape) != 2 or min(schedule.task_shape) <= 0
            or schedule.tile_order != 'row-major'):
        return schedule
    if task_working_bytes(shape, schedule) > cache_bytes * 3 // 4:
        return schedule
    return replace(schedule, shared_packing=False, preparation_splits=1)


def select_column_packing(schedule, shape, cache_bytes):
    if (not cache_bytes or cache_bytes <= 0 or len(shape) != 3 or min(shape) <= 0
            or schedule.matrix_engine != 'sme' or schedule.threads < 4
            or not schedule.shared_packing or not schedule.direct_rhs
            or schedule.task_axis != 1 or schedule.task_shape or schedule.task_rows
            or schedule.task_policy != 'static' or schedule.tile_order != 'row-major'):
        return schedule
    m, n, k = shape
    bm, bn, _ = schedule.tile
    columns = (n + schedule.threads * bn - 1) // (schedule.threads * bn) * bn
    # Reuse compact RHS slabs instead of repeatedly traversing full-row strides.
    if m <= bm or 8 * k * n <= cache_bytes or working_bytes(k, bm, columns) > cache_bytes:
        return schedule
    return replace(schedule, direct_rhs=False)


def select_task_group(kernel, schedule, cache_bytes):
    if (not cache_bytes or cache_bytes <= 0 or schedule.threads < 2
            or schedule.matrix_engine != 'sme' or schedule.task_policy != 'static'
            or schedule.tile_order != 'row-major' or schedule.tile_group
            or len(kernel.outputs) != 1 or kernel.outputs[0].op != 'matmul'
            or kernel.outputs[0].dtype.value != 'f64'):
        return schedule
    dot = kernel.outputs[0]
    if not all((*dot.shape, dot.args[0].shape[1])):
        return schedule
    from .partition import partition

    plan = partition(kernel, schedule)
    if not plan.tasks:
        return schedule
    rows = max(task.kernel.outputs[0].shape[0] for task in plan.tasks)
    columns = max(task.kernel.outputs[0].shape[1] for task in plan.tasks)
    k = dot.args[0].shape[1]
    budget = cache_bytes * 3 // 4
    if 8 * k * columns <= budget:
        return schedule
    bm, bn, _ = schedule.tile
    nr, nc = (rows + bm - 1) // bm, (columns + bn - 1) // bn

    def powers(count):
        value = 2
        while value <= count:
            yield value
            value *= 2

    # Require reuse in both axes instead of exchanging all A reuse for B reuse.
    choices = [(gm, gn) for gm in powers(nr) for gn in powers(nc)
               if gm > 1 and gn < nc
               and working_bytes(k, bm * gm, bn * gn) <= budget]
    group = max(choices, key=lambda g: (g[0] * g[1], -abs(bm * g[0] - bn * g[1])), default=())
    return replace(schedule, tile_group=group) if group else schedule


def _parallel_schedule(kernel, schedule, *, compiler, target, backend, workers):
    from .cache_locality import private_l2_bytes

    if serial_schedule(kernel, target) != schedule:
        return schedule
    dot = kernel.outputs[0]
    m, n = dot.shape
    k = dot.args[0].shape[1]
    if workers < 2 or m * n * k < 32768 * workers * (target.sve_bits // 64):
        return schedule
    # Parallel ownership uses its separately qualified row-major cache model.
    seed = _serial_schedule(kernel, target, singleton_output=False)
    candidate = replace(seed, threads=workers, task_policy='static', shared_packing=True,
                        direct_rhs=True, preparation_splits=min(4, workers), tile_order='row-major',
                        tile_group=())
    candidate = select_grid(candidate, (m, n, k), private_l2_bytes(target))
    try:
        estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
    except (ValueError, NotImplementedError):
        return schedule
    if estimate.workspace_bytes > 1 << 30:
        return schedule
    local = select_local_preparation(candidate, (m, n, k), private_l2_bytes(target))
    if local == candidate:
        packed = select_column_packing(candidate, (m, n, k), private_l2_bytes(target))
        if packed == candidate:
            return candidate
        try:
            packed_estimate = compiler.inspect(kernel, schedule=packed, target=target, backend=backend)
        except (ValueError, NotImplementedError):
            return candidate
        return packed if packed_estimate.workspace_bytes <= 1 << 30 else candidate
    try:
        local_estimate = compiler.inspect(kernel, schedule=local, target=target, backend=backend)
    except (ValueError, NotImplementedError):
        return candidate
    return local if local_estimate.workspace_bytes <= 1 << 30 else candidate


def parallel_schedule(kernel, schedule, *, compiler, target, backend, workers):
    selected = _parallel_schedule(kernel, schedule, compiler=compiler, target=target,
                                  backend=backend, workers=workers)
    if schedule != serial_schedule(kernel, target):
        return selected
    from .cache_locality import private_l2_bytes

    from .fp64_segmented import select_shared_packing
    cache = private_l2_bytes(target)
    selected = select_task_group(kernel, selected, cache)
    return select_shared_packing(kernel, selected, target, cache)
