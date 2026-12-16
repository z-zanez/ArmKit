"""Candidate accounting for hard-deadline worker recovery, without user knobs."""

from dataclasses import replace
import subprocess

from .tuning_order import prepare_search_order


class CandidateTimeout(subprocess.TimeoutExpired):
    def __init__(self, command, seconds, progress):
        super().__init__(command, seconds)
        self.progress = progress


def search_contract(configurations, options, seconds):
    policy = options.get('policy')
    reference = policy.reference_index if policy is not None else None
    priority, allowed = prepare_search_order(options.get('search_order'), len(configurations),
                                             options.get('max_candidates', 32), reference)
    result = dict(configurations=[c.to_dict() for c in configurations],
        priority=priority, allowed=sorted(allowed), reference=reference,
        phase_seconds=seconds / min(4, max(1, len(allowed))))
    from .group_schedule import GroupScheduleConfig
    if configurations and type(configurations[0]) is GroupScheduleConfig:
        result['kind'] = 'group'
    return result


def surviving_candidates(contract, excluded, options):
    """Never promote a candidate outside the original ordered search budget."""
    from .tuning import TuningConfig
    excluded = set(excluded)
    if not excluded <= set(contract['allowed']):
        raise ValueError('invalid isolated excluded candidate')
    if contract['reference'] in excluded:
        raise ValueError('cannot discard the confirmation reference')
    indices = [i for i in range(len(contract['configurations'])) if i not in excluded]
    allowed = set(contract['allowed']) - excluded
    if not allowed:
        raise ValueError('no isolated candidates remain in the original budget')
    configuration_type = TuningConfig
    if contract.get('kind') == 'group':
        from .group_schedule import GroupScheduleConfig
        configuration_type = GroupScheduleConfig
    elif 'kind' in contract:
        raise ValueError('unknown isolated configuration kind')
    configs = tuple(configuration_type.from_dict(contract['configurations'][i]) for i in indices)
    options = dict(options)
    if excluded:
        options['max_candidates'] = len(allowed)
        options['search_order'] = [indices.index(i) for i in contract['priority'] if i not in excluded]
        if options.get('policy') is not None:
            options['policy'] = replace(options['policy'], reference_index=indices.index(contract['reference']))
    return configs, indices, options


def can_continue(contract, excluded, progress):
    candidate = progress.get('candidate')
    return (type(candidate) is int and candidate in contract['allowed']
            and candidate not in excluded and candidate != contract['reference']
            and bool(set(contract['allowed']) - set(excluded) - {candidate}))
