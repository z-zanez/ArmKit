"""Cache-bounded output ownership for strict FP64, without profiling."""
from dataclasses import replace


def working_bytes(rows, k, tile_columns):
    return 8 * (rows * k + k * tile_columns + rows * tile_columns)


def select_grid(previous, shape, cache_bytes):
    if (not cache_bytes or cache_bytes <= 0 or len(shape) != 3 or min(shape) <= 0
            or previous.matrix_engine != 'sve' or previous.math_mode != 'strict'
            or previous.threads < 4 or previous.task_policy != 'static'
            or previous.shared_packing or len(previous.task_shape) != 2
            or all(previous.task_shape) or not any(previous.task_shape)):
        return previous
    m, n, k = shape
    bm, bn, bk = previous.tile
    if bk != 1:
        return previous
    workers = previous.threads
    # Reserve capacity for source lines, loop state and imperfect residency.
    budget = cache_bytes * 3 // 4
    old_rows = min(m, previous.task_shape[0] or m)
    if working_bytes(old_rows, k, bn) <= budget:
        return previous
    choices = []
    for row_groups in range(2, workers):
        if workers % row_groups:
            continue
        col_groups = workers // row_groups
        if col_groups < 2:
            continue
        rows = (m + row_groups * bm - 1) // (row_groups * bm) * bm
        cols = (n + col_groups * bn - 1) // (col_groups * bn) * bn
        actual_rows, actual_cols = (m + rows - 1) // rows, (n + cols - 1) // cols
        tasks = actual_rows * actual_cols
        if (rows >= m or cols >= n or rows < 2 * bm or cols < bn
                or tasks > workers or tasks * 4 < workers * 3
                or k * cols * 8 < 65536
                or working_bytes(rows, k, bn) > budget):
            continue
        # Minimize repeated RHS panel production among cache-fitting grids.
        choices.append((actual_rows * k * n * 8, -tasks, rows * cols, rows, cols))
    if not choices:
        return previous
    *_, rows, cols = min(choices)
    return replace(previous, task_shape=(rows, cols), task_rows=0)
