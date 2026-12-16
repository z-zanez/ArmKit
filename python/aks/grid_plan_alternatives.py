"""One bounded structural alternative in the existing complete-grid search."""
from copy import deepcopy
import json

POLICY = 'source-structure-alternative-v1'


def _same(a, b):
    return json.dumps(a, sort_keys=True, separators=(',', ':')) == json.dumps(b, sort_keys=True, separators=(',', ':'))


def _parent(base):
    return next((i for i, row in enumerate(base['candidates'])
                 if row['status'] == 'inspected'
                 and row['plan']['physical_grid'] != row['plan']['logical_grid']), None)


def _visible(base, alternative, limit):
    if alternative['status'] != 'inspected':
        return base['candidates']
    # Keep the existing default anchor; use one slot for structure diversity.
    return [base['candidates'][0], alternative, *base['candidates'][1:limit-1]]


def extend(grid_function, bound, base, *, limit, storage, shared_runtime, planning_budget):
    function = grid_function.function
    if (limit < 2 or function.schedule is not None
            or (function.policy is not None and function.policy.reuse != 'auto')
            or 'sme' not in function.resources.target.features):
        return base
    parent = _parent(base)
    if parent is None:
        return base
    original = base['candidates'][parent]
    selected = bound.signature.bind(*bound.args, **bound.kwargs)
    selected.arguments.update(original['tiles'])
    from .logical_tile_plans import inspect_plan
    from .logical_portfolio import costs
    from .frontend import FrontendError
    alternative = dict(tiles=deepcopy(original['tiles']), variant_of=parent,
                       shape_rank=original['shape_rank'])
    try:
        traced, _, schema = function._bind_artifact(selected.args, selected.kwargs)
        grid = grid_function._resolve(schema)
        plan = inspect_plan(function, traced, grid, storage=storage,
                            shared_runtime=shared_runtime, planning_budget=planning_budget,
                            program_grouping='original')
        if plan['result_contract'] != original['plan']['result_contract']:
            raise ValueError('original grid changes public result contract')
        if plan['numerical_source_hashes'] == original['plan']['numerical_source_hashes']:
            return base
        alternative.update(status='inspected', heuristic=deepcopy(original['heuristic']),
                           plan=plan, graph_costs=costs(plan))
    except (ValueError, NotImplementedError, FrontendError) as error:
        if isinstance(error, FrontendError) and not isinstance(error.__context__, (ValueError, NotImplementedError)):
            raise
        alternative.update(status='unsupported', reason=str(error))
    return dict(candidate_policy=POLICY, base_portfolio=base, alternatives=[alternative],
                candidates=_visible(base, alternative, limit),
                considered=[*base['considered'], alternative],
                inspection_limit=base['inspection_limit']+1,
                compilation_performed=False, performance_predicted=False, selection_changed=False)


def validate(portfolio, limit):
    """Validate the extension; the caller still validates the historical base."""
    required = {'candidate_policy', 'base_portfolio', 'alternatives', 'candidates',
                'considered', 'inspection_limit', 'compilation_performed',
                'performance_predicted', 'selection_changed'}
    if type(portfolio) is not dict or set(portfolio) != required or portfolio['candidate_policy'] != POLICY:
        raise ValueError('invalid structural portfolio')
    base = portfolio['base_portfolio']
    if (limit < 2 or base.get('candidate_policy') == POLICY
            or len(portfolio['alternatives']) != 1
            or portfolio['inspection_limit'] != base['inspection_limit']+1
            or any(portfolio[k] is not False for k in (
                'compilation_performed', 'performance_predicted', 'selection_changed'))):
        raise ValueError('invalid structural inspection budget')
    alternative, = portfolio['alternatives']
    parent = alternative['variant_of']
    if type(parent) is not int or parent != _parent(base):
        raise ValueError('invalid structural parent')
    original = base['candidates'][parent]
    if (not _same(alternative['tiles'], original['tiles'])
            or alternative['shape_rank'] != original['shape_rank']):
        raise ValueError('structural candidate changed logical tiles')
    if alternative['status'] == 'inspected':
        plan = alternative['plan']
        if (plan.get('program_grouping') != 'original'
                or plan['physical_grid'] != plan['logical_grid']
                or plan['logical_grid'] != original['plan']['logical_grid']
                or plan['result_contract'] != original['plan']['result_contract']
                or plan['numerical_source_hashes'] == original['plan']['numerical_source_hashes']
                or not _same(alternative['heuristic'], original['heuristic'])):
            raise ValueError('invalid original-grid candidate')
    elif alternative['status'] != 'unsupported' or not alternative.get('reason'):
        raise ValueError('invalid structural candidate status')
    if (not _same(portfolio['considered'], [*base['considered'], alternative])
            or not _same(portfolio['candidates'], _visible(base, alternative, limit))):
        raise ValueError('structural candidates differ from bounded portfolio')
    return base, alternative


def identity(row):
    grouping = row['plan'].get('program_grouping', 'auto')
    if grouping not in ('auto', 'original'):
        raise ValueError('invalid program grouping')
    if grouping == 'original' and row['plan']['physical_grid'] != row['plan']['logical_grid']:
        raise ValueError('original-grid candidate was aggregated')
    return json.dumps([row['tiles'], grouping], sort_keys=True, separators=(',', ':'))
