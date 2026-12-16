"""Outer-grid resource alternatives, separate from serial program schedules."""

from .tuning import _json


def worker_alternatives(configs, pool, count, *, automatic, reference_index=0):
    workers = len(pool.cpus)
    budgets = tuple(dict.fromkeys(n for n in (workers // 2, workers // 4)
                                 if 1 <= n < workers and n <= count))
    if not automatic or not hasattr(pool._handle, 'aks_pool_view_create'):
        budgets = ()
    # Preserve every original index up to the confirmation reference.
    prefix = reference_index + 1
    selected, sizes, families = list(configs[:prefix]), [workers] * prefix, set()
    for index, config in enumerate(configs):
        if index >= prefix:
            selected.append(config)
            sizes.append(workers)
        family = (config.backend, config.schedule.matrix_engine,
                  None if config.partition is None else _json(config.partition.to_dict()))
        if family in families or len(families) >= 4: continue
        families.add(family)
        for budget in budgets:
            selected.append(config)
            sizes.append(budget)
    return tuple(selected), sizes


def validate_budgets(request):
    configs = request['configurations']
    workers = len(request['context']['pool_cpus'])
    budgets = request.get('worker_budgets', [workers] * len(configs))
    if (type(budgets) is not list or len(budgets) != len(configs) or
            any(type(n) is not int or not 1 <= n <= workers for n in budgets)):
        raise ValueError('invalid grid worker budgets')
    if len({(_json(c), n) for c, n in zip(configs, budgets)}) != len(configs):
        raise ValueError('duplicate grid configuration and worker budget')
    return budgets
