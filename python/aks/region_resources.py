"""Bounded joint ZA geometry and scratch choices for structured matrix code."""

import math

from .schedule import Schedule
from .tuning import TuningConfig, _json


def _geometries(kernel, lanes):
    products = [n for n in kernel.semantic_nodes if n.op in ('matmul', 'batched_matmul')]

    def work(pair):
        rows, columns = pair
        outer_products = loads = 0
        for node in products:
            m, n = node.shape[-2:]
            blocks = ((m + lanes * rows - 1) // (lanes * rows)
                      * ((n + lanes * columns - 1) // (lanes * columns)))
            groups = math.prod(node.shape[:-2]) * node.args[0].shape[-1]
            outer_products += groups * blocks * rows * columns
            loads += groups * blocks * (rows + columns)
        return outer_products, loads

    # At most four ZA tiles; ordering covers shape-efficient geometry first,
    # without claiming to predict latency or dynamic branch/loop frequencies.
    return sorted(((1, 1), (1, 2), (2, 1), (2, 2), (1, 4), (4, 1)), key=work)


def _identity(row):
    config = row['configuration']
    contract = dict(config['schedule'])
    for key in ('tile', 'workspace_reuse', 'state_rotation'):
        contract.pop(key, None)
    return _json(dict(backend=config['backend'], contract=contract, estimate=row['estimate']))


def region_resource_alternatives(plan, kernel, compiler, target):
    """Preserve old candidates; inspect, deduplicate and bound extra choices."""
    from .auto_schedule import SchedulePlan
    from .region_sme import has_region_products
    report = plan.report
    if ('region_resources' in report or not has_region_products(kernel)
            or not target.sme_bits or not target.sve_bits
            or not {'sme', 'sve', 'sve2'} <= set(target.features)):
        return plan
    old = report['candidates']
    known = {_json(row['configuration']) for row in old}
    identities = {}
    for row in old:
        config = TuningConfig.from_dict(row['configuration'])
        if (row['status'] == 'eligible' and config.partition is None
                and config.schedule.matrix_engine == 'sme' and config.schedule.threads == 1):
            identities.setdefault(_identity(row), row['configuration'])
    lanes = target.sme_bits // 32
    examined, families = [], []
    for rows, columns in _geometries(kernel, lanes):
        family = []
        for reuse, rotate in ((False, False), (True, False), (True, True)):
            config = TuningConfig(Schedule(matrix_engine='sme', tile=(rows * lanes, columns * lanes, 32),
                workspace_reuse=reuse, state_rotation=rotate,
                bf16_mode=report['bf16_mode'], output_layout=report['output_layout']), report['backend'])
            if _json(config.to_dict()) in known:
                continue
            row = dict(configuration=config.to_dict())
            try:
                estimate = compiler.inspect(kernel, backend=config.backend, schedule=config.schedule, target=target)
            except (ValueError, NotImplementedError) as error:
                row.update(status='unsupported', reason=str(error))
            else:
                row.update(estimate=estimate.to_dict(),
                    status='eligible' if estimate.workspace_bytes <= report['workspace_limit'] else 'workspace-skipped')
                if row['status'] == 'eligible':
                    identity = _identity(row)
                    if identity in identities:
                        row.update(status='source-equivalent', equivalent_to=identities[identity])
                    else:
                        identities[identity] = row['configuration']
                        family.append(row)
            examined.append(row)
        # Let each geometry offer a memory-feasible representative before
        # offering its other storage strategies. Measurement decides the winner.
        family.sort(key=lambda row: row['estimate']['workspace_bytes'])
        families.append(family)
    additions = [family[0] for family in families if family]
    # Geometry diversity must not crowd out a distinct rotation strategy.
    policies = {(r['configuration']['schedule'].get('workspace_reuse', False),
                 r['configuration']['schedule'].get('state_rotation', False)) for r in additions}
    for family in families:
        for row in family:
            schedule = row['configuration']['schedule']
            policy = (schedule.get('workspace_reuse', False), schedule.get('state_rotation', False))
            if policy not in policies:
                additions.append(row)
                policies.add(policy)
    for index in range(1, 3):
        for family in families:
            if index < len(family) and family[index] not in additions and len(additions) < 12:
                additions.append(family[index])
    selected = {_json(row['configuration']) for row in additions}
    for row in examined:
        row['selected'] = _json(row['configuration']) in selected
    position = next((i + 1 for i, row in enumerate(old) if row['status'] == 'eligible'), 0)
    report['candidates'] = old[:position] + additions + old[position:]
    report['region_resources'] = dict(version=1, max_candidates=12, candidates=len(additions),
        policy='reference-first-geometry-diverse', equivalence='emitted-source-workspace-and-launch-contract',
        considered=examined)
    return SchedulePlan(report)
