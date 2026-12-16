"""Search-local pruning for identical ordered group execution contracts."""

import json

from .tuning_equivalence import execution_identity, validate_equivalence


def group_execution_identity(config, executable, binaries):
    from .group import GroupedExecutable
    from .tuning import TuningConfig

    if type(executable) is not GroupedExecutable or not executable.children:
        return None
    members = [execution_identity(TuningConfig(schedule, config.backend), child, binaries)
               for schedule, child in zip(config.schedules, executable.children)]
    if any(member is None for member in members):
        return None
    result = dict(version=1, kind='group', policy=config.policy,
        group=executable.group.to_dict(include_sources=False),
        workers=executable.estimate.workers, workspace_bytes=executable.workspace_bytes,
        workspace_offsets=list(executable.estimate.workspace_offsets), members=members)
    return json.loads(json.dumps(result, allow_nan=False))


def validate_group_equivalence(report):
    """Validate child identities with the ordinary checker; old reports stay valid."""
    from .group import KernelGroup
    from .tuning_order import prepare_search_order

    rows, context = report['candidates'], report['context']
    ref = report.get('selection_policy', {}).get('reference_index')
    order, allowed = prepare_search_order(None, len(rows), report['max_candidates'], ref)
    positions = {index: position for position, index in enumerate(order)}
    group = KernelGroup.from_json(json.dumps(context['group'])).to_dict(include_sources=False)
    for row in rows:
        duplicate = row['status'] == 'binary-equivalent'
        identity = row.get('execution_identity')
        if not duplicate and 'equivalent_to' in row:
            raise ValueError('unexpected group equivalence reference')
        if identity is None:
            if duplicate: raise ValueError('missing group equivalence evidence')
            continue
        estimate, config = row['preflight'], row['configuration']
        if (row['status'] not in ('measured', 'binary-equivalent') or row['index'] not in allowed
                or identity.get('version') != 1 or identity.get('kind') != 'group'
                or identity.get('policy') != config['policy'] or identity.get('group') != group
                or identity.get('workers') != len(context['pool_cpus'])
                or identity.get('workspace_bytes') != row['workspace_bytes']
                or identity.get('workspace_offsets') != estimate['workspace_offsets']
                or len(identity.get('members', [])) != len(config['schedules'])):
            raise ValueError('invalid group execution identity')
        hashes = {binary['sha256'] for binary in row['binaries']}
        used = set()
        for schedule, member, resource in zip(config['schedules'], identity['members'], estimate['members']):
            child_hashes = {binary['sha256'] for binary in member.get('libraries', [])}
            child = dict(index=0, status='measured', execution_identity=member,
                configuration=dict(schedule=schedule, backend=config['backend']),
                workspace_bytes=resource['workspace_bytes'],
                binaries=[binary for binary in row['binaries'] if binary['sha256'] in child_hashes])
            validate_equivalence(dict(candidates=[child], max_candidates=1))
            used.update(child_hashes)
        if used != hashes:
            raise ValueError('group libraries differ from ordered members')
        if duplicate:
            target = row.get('equivalent_to')
            if (type(target) is not int or not 0 <= target < len(rows)
                    or rows[target]['status'] != 'measured'
                    or positions[target] >= positions[row['index']]
                    or identity != rows[target].get('execution_identity')
                    or row['samples_ns'] or 'median_ns' in row or 'p95_ns' in row):
                raise ValueError('group equivalence lacks a preceding measured representative')
