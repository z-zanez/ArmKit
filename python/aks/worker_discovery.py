"""Bounded joint worker/layout/preparation candidates for automatic tuning."""
from dataclasses import replace

from .tuning import TuningConfig, _inspect_candidate, _json


def _reduced_budgets(workers):
    return tuple(dict.fromkeys(n for n in (workers // 2, workers // 4) if 1 < n < workers))


def _joint_worker_alternatives(plan, kernel, compiler, target, pool, inputs=None, outputs=None):
    from .auto_schedule import SchedulePlan
    if pool is None or not _reduced_budgets(len(pool.cpus)):
        return plan
    if not any(n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul') for n in kernel.nodes):
        return plan
    report = plan.report
    previous = report['candidates']
    families = {}
    for index, row in enumerate(previous):
        if row['status'] not in ('eligible', 'workspace-skipped'):
            continue
        config = TuningConfig.from_dict(row['configuration'])
        if config.partition is None:
            if config.schedule.threads != len(pool.cpus) or config.schedule.task_policy != 'static':
                continue
            family = ('direct', config.schedule.matrix_engine, config.schedule.shared_packing)
        else:
            family = ('composition', bool(config.partition.column_major), config.partition.reuse_preparations)
        # Keep one storage-feasible representative per execution family. This
        # orders inspection, not runtime performance; retain every old candidate.
        rank = (row['status'] != 'eligible', row['estimate']['workspace_bytes'], index)
        if family not in families or rank < families[family][0]:
            families[family] = (rank, index, config)
    identities = {_json(row['configuration']) for row in previous}
    featured, additions, twins = [], [], []
    budgets = _reduced_budgets(len(pool.cpus))
    for _, index, base in list(families.values())[:8]:
        featured.append(previous[index])
        for workers in budgets:
            config = replace(base, schedule=replace(base.schedule, threads=workers,
                preparation_splits=min(workers, base.schedule.preparation_splits)),
                partition=(replace(base.partition, _serial_stages=True) if base.partition is not None
                           else None))
            key = _json(config.to_dict())
            if key in identities:
                continue
            identities.add(key)
            row = dict(configuration=config.to_dict())
            try:
                estimate = _inspect_candidate(config, compiler, kernel, target, pool, inputs, outputs)
            except (ValueError, NotImplementedError) as error:
                row.update(status='unsupported', reason=str(error))
            else:
                row.update(estimate=estimate.to_dict(),
                    status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped')
            featured.append(row)
            additions.append(row)
            twins.append(dict(full=base.to_dict(), reduced=config.to_dict()))
    # Keep confirmation's reference_index=0 stable. Feature complete families
    # early enough to fit the ordinary 32-candidate search budget.
    reference = next((r for r in previous if r['status'] == 'eligible'), None)
    rows, seen = [], set()
    for row in ([reference] if reference is not None else []) + featured + previous:
        key = _json(row['configuration'])
        if key not in seen:
            seen.add(key)
            rows.append(row)
    report['candidates'] = rows
    report['worker_discovery'] = dict(version=1, pool_workers=len(pool.cpus),
        reduced_budgets=list(budgets), max_families=8, max_candidates=16,
        candidates=len(additions), twins=twins,
        selection='minimum-workspace-representative-per-layout-preparation-family',
        geometry='retained-for-paired-worker-comparison')
    return SchedulePlan(report)
