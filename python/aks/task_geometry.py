"""Bounded output-grid proposals; geometry is not a performance prediction."""

import math

from .ir import Kernel
from .partition import _grain
from .schedule import Schedule


def _task_waves(values):
    if (not isinstance(values, (tuple, list))
            or any(type(value) is not int or value < 1 for value in values)
            or len(set(values)) != len(values)):
        raise ValueError('task_waves requires unique positive integers')
    return tuple(values)


def gemm_task_shapes(kernel, schedule, *, threads, waves=(1, 2, 4)):
    """Propose row, column and balanced grids for one concrete matrix product.

    Each wave contributes at most three rank-two shapes, each with no more than
    ``threads * wave`` tasks. Nonzero extents align to compute tiles and
    dependency grains; zero leaves that output axis intact. Ordered/reduced
    axes are never split. Empty or unsplittable outputs return no proposals.
    Final partition rewriting and backend legality remain compiler decisions.
    Broadcast batches add at most output-rank + 3 shapes per wave: each axis,
    batch-only, matrix-only and mixed grids, with unit batch-axis tile grains.
    """
    if not isinstance(kernel, Kernel) or not kernel.is_concrete:
        raise ValueError('task geometry requires a concrete Kernel')
    if not isinstance(schedule, Schedule): raise TypeError('expected Schedule')
    if type(threads) is not int or threads < 1:
        raise ValueError('threads must be a positive integer')
    waves = _task_waves(waves)
    products = [n for n in kernel.nodes if n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')]
    shape = kernel.outputs[0].shape
    if len(products) == 1 and products[0].op == 'batched_matmul':
        return _batched_task_shapes(kernel, schedule, products[0], threads, waves)
    if (not waves or threads == 1 or len(products) != 1 or len(shape) != 2 or not all(shape)
            or any(n.shape != shape for n in kernel.outputs)):
        return ()
    grains = []
    try:
        for axis in range(2):
            try:
                grains.append(math.lcm(schedule.tile[axis],
                    *(_grain(n, axis) for n in kernel.outputs)))
            except NotImplementedError:
                grains.append(None)
    finally:
        _grain.cache_clear()
    cells = tuple((size + grain - 1) // grain if grain else 1
                  for size, grain in zip(shape, grains))

    def extent(axis, parts):
        if parts == 1: return 0
        width = ((cells[axis] + parts - 1) // parts) * grains[axis]
        return width if width < shape[axis] else 0

    def grid(rows, columns):
        return (extent(0, rows), extent(1, columns))

    def score(widths):
        sizes = tuple(width or size for width, size in zip(widths, shape))
        tasks = math.prod((size + width - 1) // width for size, width in zip(shape, sizes))
        # Prefer worker occupancy, then compact tasks, with a deterministic tie.
        return (-tasks, sum(sizes), widths)

    result = []
    for wave in waves:
        budget = threads * wave
        candidates = [grid(min(cells[0], budget), 1), grid(1, min(cells[1], budget))]
        balanced = min((grid(rows, min(cells[1], budget // rows))
                        for rows in range(1, min(cells[0], budget) + 1)), key=score)
        for widths in (*candidates, balanced):
            if any(widths) and widths not in result: result.append(widths)
    return tuple(result)


def _batched_task_shapes(kernel, schedule, product, threads, waves):
    shape = kernel.outputs[0].shape
    rank = len(shape)
    if (not waves or threads == 1 or rank < 3 or shape != product.shape or not all(shape)
            or any(n.shape != shape for n in kernel.outputs)):
        return ()
    grains = []
    try:
        for axis in range(rank):
            tile = 1 if axis < rank - 2 else schedule.tile[axis - rank + 2]
            try:
                grains.append(math.lcm(tile, *(_grain(n, axis) for n in kernel.outputs)))
            except NotImplementedError:
                grains.append(None)
    finally:
        _grain.cache_clear()
    cells = tuple((size + grain - 1) // grain if grain else 1
                  for size, grain in zip(shape, grains))

    def widths(axis, budget):
        result = {1: 0}
        for parts in range(2, min(cells[axis], budget) + 1):
            width = ((cells[axis] + parts - 1) // parts) * grains[axis]
            count = (shape[axis] + width - 1) // width
            if count > 1:
                result[count] = min(result.get(count, width), width)
        return tuple(result.items())

    def score(extents):
        normalized = tuple((width + grain - 1) // grain if width else cell
                           for width, grain, cell in zip(extents, grains, cells))
        return (math.prod(normalized), sum(normalized), extents)

    def balanced(axes, budget, choices, required=0):
        # Keep one best envelope per attainable task count, not a rank-wise
        # Cartesian product. This ranks geometry only, not execution time.
        states = {(1, 0): (0,) * rank}
        for axis in axes:
            updated = {}
            for (count, mask), extents in states.items():
                for parts, width in choices[axis]:
                    total = count * parts
                    if total > budget: continue
                    key = (total, mask | ((1 if axis < rank - 2 else 2) if width else 0))
                    candidate = extents[:axis] + (width,) + extents[axis+1:]
                    if key not in updated or score(candidate) < score(updated[key]):
                        updated[key] = candidate
            states = updated
        eligible = [(key, value) for key, value in states.items() if key[1] & required == required]
        if not eligible: return (0,) * rank
        return min(eligible, key=lambda item: (-item[0][0], score(item[1])))[1]

    result = []
    for wave in waves:
        budget = threads * wave
        choices = tuple(widths(axis, budget) for axis in range(rank))
        proposals = [balanced((axis,), budget, choices) for axis in range(rank)]
        proposals.extend(balanced(axes, budget, choices)
                         for axes in (range(rank - 2), range(rank - 2, rank)))
        proposals.append(balanced(range(rank), budget, choices, required=3))
        for proposal in proposals:
            if any(proposal) and proposal not in result: result.append(proposal)
    return tuple(result)
