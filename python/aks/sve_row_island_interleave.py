"""Schedule independent bounded row islands with private row-cache slots."""
from contextlib import ExitStack
import math

from .lowering import Instruction
from .sve_reduction_group import horizontal_values
from .sve_row_cache import RowCache
from .sve_row_interleave import values as interleaved_values


def lower(driver, kernel, leaves, groups, cached, exports, shape):
    if shape[0] < 2 or shape[1] < 2 * driver.lanes or not any(
            any(n.op == 'sum' for n in group) for group in groups):
        return None
    if any(len(group) > 2 for group in groups):
        return None
    from .bounded_regions import RowIsland
    islands = [RowIsland(driver, kernel, leaves, groups) for _ in range(2)]
    caches = [RowCache(island, shape, cached) for island in islands]
    body = [Instruction('workspace_begin', attrs={'buffer': slot})
            for cache in caches for slot in dict.fromkeys(entry[0] for entry in cache.slots.values())]
    group = driver.value('i64')
    rows = []
    first = driver.binary(rows, 'mul', group, driver.const(rows, 2))
    coordinates = (first, driver.binary(rows, 'add', first, driver.const(rows, 1)))

    def emit(owners, active_caches, row_ids, target, *, paired):
        for owner, cache in zip(owners, active_caches):
            owner.region_values.clear()
            for entry in cache.slots.values():
                entry[1] = False
            cache.install()
        try:
            for reductions in groups:
                with ExitStack() as contexts:
                    for cache in active_caches:
                        contexts.enter_context(cache.consumer(tuple(n.args[0] for n in reductions)))
                    if paired and any(n.op == 'sum' for n in reductions):
                        results = interleaved_values(tuple((owner, reductions, (row,))
                            for owner, row in zip(owners, row_ids)), target)
                    else:
                        results = [horizontal_values(owner, reductions, (row,), target)
                                   for owner, row in zip(owners, row_ids)]
                for owner, result in zip(owners, results):
                    owner.region_values.update(zip(reductions, result))
            for owner, cache, row in zip(owners, active_caches, row_ids):
                for source, destination in zip(kernel.outputs, exports):
                    full = source.shape == shape
                    columns, chunk = [], driver.value('i64')
                    col = (driver.binary(columns, 'mul', chunk, driver.const(columns, driver.lanes))
                           if full else driver.const(columns, 0))
                    count = (driver.binary(columns, 'sub', driver.const(columns, shape[1]), col)
                             if full else driver.const(columns, 1))
                    predicate = driver.emit(columns, 'arm_predicate', 'vpred', count)
                    indices = (row, col) if len(source.shape) == 2 else (row,)
                    with cache.consumer((source,)):
                        value = owner.vector_expression(source, indices, 1 if full else -1,
                                                        predicate, columns, {})
                    offset = driver.linear_offset(destination.shape, indices, columns,
                                                  driver.materialized[destination][0] // 4)
                    columns.append(Instruction('arm_workspace_store', args=(predicate, offset, value)))
                    if full:
                        target.append(Instruction('for', attrs={'iv': chunk,
                            'extent': math.ceil(shape[1] / driver.lanes)}, body=columns))
                    else:
                        target.extend(columns)
        finally:
            for cache in active_caches:
                cache.restore()

    emit(islands, caches, coordinates, rows, paired=True)
    body.append(Instruction('for', attrs={'iv': group, 'extent': shape[0] // 2,
        'bounded_row_island': len(cached), 'interleaved_island_rows': 2}, body=rows))
    if shape[0] % 2:
        emit(islands[:1], caches[:1], (driver.const(body, shape[0] - 1),), body, paired=False)
    return body
